"""Context budget checks shared by the Canary and baseline CLIs."""
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch

import inference
from baseline import inference as baseline
from tools.canary import decoding


def parse(entry, *extra):
    return entry.args([
        "--dataset", "gpqa", "--runtime", ".", "--small-model", "small",
        "--large-model", "large", "--output", "unused.jsonl", *extra,
    ])


@pytest.mark.parametrize("router", ["canary", "slm", "llm", "r2r"])
def test_context_option(router):
    entry = inference if router == "canary" else baseline
    flags = ["--router", router]
    if router == "r2r":
        flags += ["--checkpoint", "r2r.pt"]
    assert parse(entry, *flags).context_window == (8192 if entry is inference else 32768)
    args = parse(entry, *flags, "--context-window", "32768")
    assert decoding.engine_options(args, "model")["max_model_len"] == 32768
    for invalid in ("0", "-1", "32769"):
        with pytest.raises(SystemExit):
            parse(entry, *flags, "--context-window", invalid)


def test_long_prompt_and_warmup():
    tokenizer = Mock()
    tokenizer.apply_chat_template.return_value = [1] * 9000
    rows = [{"problem": "Q", "id": "1"}]
    with patch.dict(sys.modules, {"vllm": SimpleNamespace(SamplingParams=SimpleNamespace)}):
        with pytest.raises(ValueError):
            decoding.prepare(rows, tokenizer)
        for cap, expected in [(None, 23768), (64, 64)]:
            _, params = decoding.prepare(rows, tokenizer, cap, context_window=32768)
            assert params[0].max_tokens == expected


def test_long_penalty_buffer():
    runner = SimpleNamespace(
        sampler=SimpleNamespace(),
        input_batch=SimpleNamespace(
            req_ids=["x"], token_ids_cpu=np.array([[0] + [1] * 32767])
        ),
        requests={"x": SimpleNamespace(prompt_token_ids=[0], output_token_ids=[1] * 32767)},
    )
    args = parse(inference, "--context-window", "32768", "--max-num-seqs", "1",
                 "--reuse-penalty-buffer")
    decoding.install_penalties(SimpleNamespace(model_runner=runner), args,
                               decoding.generated_penalty, dual=False)
    result = runner.sampler.apply_penalties(torch.tensor([[1.15, 1.15]]), None, [[]])
    torch.testing.assert_close(result, torch.tensor([[1.15, 1.0]]))


def test_grade_context_mismatch(tmp_path):
    args = parse(inference, "--context-window", "32768")
    args.input_jsonl = args.output = tmp_path / "records"
    args.output.touch()
    (tmp_path / "records.summary.json").write_text('{"context_window": 8192}')
    with pytest.raises(ValueError, match="context_window"):
        decoding.grade_saved(args, [])

