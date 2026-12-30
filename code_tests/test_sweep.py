from baseline import inference as entry
from types import SimpleNamespace
import pytest
import torch


def test_canary_features_threshold_and_batch_order():
    from tools.vllm_duo.router import CanaryMarginRouter

    class Head:
        config = {"top_k": 2}

        def __call__(self, features):
            self.features = features
            return features[:, 0].float()

    embedding = torch.tensor([[10.0, 11.0], [20.0, 21.0], [30.0, 31.0]])
    hidden = torch.tensor([[-1.0, 7.0], [0.0, 8.0], [1.0, 9.0]])
    logits = torch.tensor([[1.0, 4.0, 2.0], [5.0, 2.0, 3.0], [1.0, 2.0, 6.0]])
    router = CanaryMarginRouter.__new__(CanaryMarginRouter)
    router.head = Head()
    router.threshold = 0.5
    router.runner = SimpleNamespace(
        execute_model_state=SimpleNamespace(logits=logits),
        model=SimpleNamespace(embed_input_ids=lambda ids: embedding[ids]),
    )
    assert router.decide(["c", "a", "b"], hidden) == [0, 1, 1]
    # Explicit expected features check the candidate embedding and descending logits.
    torch.testing.assert_close(
        router.head.features,
        torch.tensor(
            [
                [-1.0, 7.0, 4.0, 2.0, 20.0, 21.0],
                [0.0, 8.0, 5.0, 3.0, 10.0, 11.0],
                [1.0, 9.0, 6.0, 2.0, 30.0, 31.0],
            ],
            dtype=torch.float16,
        ),
    )
    router.threshold = 1.0
    assert router.decide_device(["c", "a", "b"], hidden).tolist() == [0, 0, 0]
    with pytest.raises(ValueError, match="one hidden state"):
        router.decide(["c"], hidden)


def cli(router, *extra):
    return entry.args(
        [
            "--router",
            router,
            "--small-model",
            "s",
            "--large-model",
            "l",
            "--output",
            "o",
            "--runtime",
            ".",
            *extra,
        ]
    )


@pytest.mark.parametrize(
    "router", ["canary", "r2r", "citer", "collm", "entropy", "random", "force_slm", "force_llm"]
)
def test_duo_defaults(router):
    from vllm_dual.config import DualModelConfig

    extra = ["--checkpoint", "file"] if router in ("r2r", "citer") else []
    a = cli(router, *extra)
    options = entry.engine_options(a)
    assert (options["max_model_len"], options["max_cudagraph_capture_size"]) == (32768, 1024)
    cfg = DualModelConfig.from_additional_config(options["additional_config"])
    assert (cfg.queued_flush_positions, cfg.queued_wait_rounds) == (256, 4)
    assert all(getattr(cfg, name) for name in ("incremental_penalty", *a.duo_switches))
    assert cfg.router_type == entry.ROUTERS[router]


@pytest.mark.parametrize("router,ks", [("eagle3", [1, 2, 3, 4, 5]), ("suffix", [4, 8, 16, 24])])
def test_speculative_options(tmp_path, router, ks):
    (tmp_path / "config.json").write_text("{}")
    extra = ["--draft-model", str(tmp_path)] if router == "eagle3" else []
    for k in ks:
        a = cli(router, *extra, "--draft-tokens", str(k), "--split", "validation")
        opts = entry.engine_options(a)
        assert opts["model"] == "l" and "additional_config" not in opts
        assert opts["speculative_config"]["num_speculative_tokens"] == k
        assert opts["speculative_config"]["method"] == router
        assert a.defer_grading and a.threshold is None
    with pytest.raises(SystemExit):
        cli(router, *extra, "--split", "validation", "--limit", "2")
    with pytest.raises(SystemExit):
        cli(router, *extra, "--incremental-penalty")


def test_penalty_excludes_prompt_and_keeps_draft_history():
    from dataclasses import dataclass

    @dataclass
    class Metadata:
        prompt_token_ids: torch.Tensor

    def capture(logits, metadata, *args):
        assert metadata.prompt_token_ids.shape == (2, 0)
        return args[-1]

    runner = SimpleNamespace(
        sampler=SimpleNamespace(apply_penalties=capture),
        rejection_sampler=SimpleNamespace(apply_penalties=capture),
    )
    entry.speculative_penalties(runner)
    m = Metadata(torch.ones(2, 4))
    for sampler in (runner.sampler, runner.rejection_sampler):
        assert sampler.apply_penalties(None, m, [[1], [1, 2]]) == [[1], [1, 2]]
    assert m.prompt_token_ids.shape == (2, 4)


@pytest.mark.parametrize("batch", [16, 32])
def test_fixed_commands(batch, monkeypatch):
    import gsm8k_b16 as fixed

    monkeypatch.delenv("GSM8K_OUTPUT", raising=False)
    assert fixed.output_dir(16) != fixed.output_dir(32)
    assert fixed.METHODS == ("llm", "slm", "canary", "citer", "collm", "r2r")
    for method in fixed.METHODS:
        a = entry.args(fixed.command(method, batch)[1:])
        assert a.threshold == fixed.THRESHOLDS.get(method)
        assert a.incremental_penalty and a.large_batch_stats == (method != "slm")
        assert a.max_num_seqs == batch and a.context_window == a.max_num_batched_tokens == 32768
        assert a.max_cudagraph_capture_size == 1024 and "Qwen3-32B" in a.large_model
        assert ("CoLLM" in a.small_model) == (method == "collm")
        if method in fixed.THRESHOLDS:
            assert all(getattr(a, name) for name in fixed.FLAGS)
            assert (a.queued_flush_positions, a.queued_wait_rounds) == (256, 4)


def test_sweep_plan(tmp_path):
    import os
    from pathlib import Path
    import subprocess

    plan = subprocess.check_output(
        ["bash", "sweep.sh", "plan"],
        cwd=Path(__file__).resolve().parents[1],
        env=dict(
            os.environ,
            CANARY_WORK=str(tmp_path),
            SWEEP_DIR=str(tmp_path / "out"),
            SWEEP_PAIRS="qwen8 qwen32 gemma27",
        ),
        text=True,
    ).splitlines()
    assert len(set(plan)) == len(plan) == 212
    assert "qwen32 bbh collm 0.4" in plan
    assert "gemma27 gpqa suffix tune" in plan
    assert "qwen8 gsm8k eagle3 tune" in plan
    assert not any("rstitch" in line for line in plan)


def test_timing_selection_uses_only_complete_verified_runs(tmp_path, monkeypatch):
    import json
    from baseline import sweep_results as sweep

    bench = tmp_path / "development"
    timing = tmp_path / "timing_dev"
    timing.mkdir()
    meta = dict(files={"bbh": "hash"}, counts={"bbh": 49}, sources={"bbh": "demo"})
    (timing / "manifest.json").write_text(json.dumps(meta))
    folder = tmp_path / "bbh" / "suffix"
    monkeypatch.setattr(sweep, "MAX_NUM_SEQS", 16)
    monkeypatch.setattr(sweep, "bench", bench, raising=False)
    monkeypatch.setattr(sweep, "nv", 1, raising=False)
    monkeypatch.setattr(sweep, "capture_size", 1024, raising=False)
    monkeypatch.setattr(sweep, "grids", {"suffix": ["8", "4"]}, raising=False)
    for k in (8, 4):
        file = folder / "validation" / f"k{k}" / "run1.jsonl"
        file.parent.mkdir(parents=True)
        file.write_text("{}\n")
        row = dict(
            router="suffix",
            dataset="bbh",
            context_window=32768,
            split="validation",
            max_cudagraph_capture_size=1024,
            max_num_seqs=16,
            max_num_batched_tokens=32768,
            num_shards=1,
            output_tokens_per_second=500,
            verified_draft_tokens=7,
            engine=dict(speculative_config=dict(method="suffix", num_speculative_tokens=k)),
            questions=49,
            validation_sha256="hash",
            output_sha256=sweep.digest(file),
            validation_source="demo",
        )
        summary = file.with_name(file.name + ".summary.json")
        summary.write_text(json.dumps(row))
        if k == 8:
            assert sweep.best(folder, "suffix") is None
    assert sweep.best(folder, "suffix") == "k4"
    monkeypatch.setattr(sweep, "MAX_NUM_SEQS", 32)
    assert sweep.best(folder, "suffix") is None
    monkeypatch.setattr(sweep, "MAX_NUM_SEQS", 16)
    summary.write_text(json.dumps(dict(row, verified_draft_tokens=0)))
    assert sweep.best(folder, "suffix") is None
    summary.write_text(json.dumps(row))
    file.write_text("truncated")
    assert sweep.best(folder, "suffix") is None

def test_sweep_batch_size(tmp_path):
    import csv
    import os
    from pathlib import Path
    import subprocess

    out = tmp_path / "sweep"
    env = dict(os.environ, CANARY_WORK=str(tmp_path), SWEEP_DIR=str(out),
               SWEEP_PAIRS="qwen32", MAX_NUM_SEQS="32")

    def invoke(*args):
        return subprocess.run(["bash", "sweep.sh", *args], cwd=Path(__file__).resolve().parents[1],
                              env=env, capture_output=True, text=True)

    for size, options, folder in ((32, [], "b32"), (128, ["--max_num_seq", "128"], "b128"),
                                  (16, ["--max-num-seqs", "16"], "")):
        assert invoke("report", *options).returncode == 0
        for name in ("summary.csv", "validation.csv"):
            with (out / folder / name).open() as f:
                assert {row["max_num_seqs"] for row in csv.DictReader(f)} == {str(size)}
    for invalid in ("0", "3.5", "-1", "32769", "abc"):
        assert invoke("plan", "--max-num-seqs", invalid).returncode == 2


def test_llm_allocator_respects_explicit_settings(monkeypatch):
    import os

    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    monkeypatch.delenv("PYTORCH_ALLOC_CONF", raising=False)
    monkeypatch.setattr(entry.decoding, "run", lambda *args, **kwargs: None)
    entry.run(cli("slm"), [], [])
    assert "PYTORCH_ALLOC_CONF" not in os.environ
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "backend:cudaMallocAsync")
    entry.run(cli("llm"), [], [])
    assert "PYTORCH_ALLOC_CONF" not in os.environ
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF")
    entry.run(cli("llm"), [], [])
    assert os.environ["PYTORCH_ALLOC_CONF"] == "expandable_segments:True"
    monkeypatch.setenv("PYTORCH_ALLOC_CONF", "backend:cudaMallocAsync")
    entry.run(cli("llm"), [], [])
    assert os.environ["PYTORCH_ALLOC_CONF"] == "backend:cudaMallocAsync"
