"""Score Qwen3-0.6B on the exact prefixes of saved Qwen3 LLM generations."""
import argparse
import csv
import hashlib
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import torch

from tools.canary.data import read_jsonl, sha256
from tools.evaluation import DATA, inputs


def load_shard(path, tokenizer, root, meta):
    task = meta["dataset"]
    args = argparse.Namespace(dataset=task, benchmark_root=root, gold_dir=None, limit=None,
                              num_shards=meta["num_shards"], shard_index=meta["shard_index"])
    _, questions = inputs(args)
    expected = dict(router="llm", release=DATA["version"], temperature=0, thinking=True,
                    repetition_penalty=1.15, output_sha256=sha256(path),
                    test_sha256=sha256(args.input_jsonl), questions=len(questions))
    for key, value in expected.items():
        if meta.get(key) != value:
            raise ValueError(f"{path}: unexpected {key}")

    prompts, rows = [], []
    for q, out in zip(questions, read_jsonl(path), strict=True):
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": q["problem"]}],
            tokenize=True, add_generation_prompt=True, enable_thinking=True,
        )
        prompts.append({"prompt_token_ids": list(prompt)})
        y = out["output_token_ids"]
        if q["id"] != out["id"] or not y or out["large_tokens"] != len(y):
            raise ValueError(f"{path}: invalid LLM output for {q['id']}")
        if len(prompt) + len(y) > meta["context_window"]:
            raise ValueError(f"{path}: context overflow")
        rows.append((len(prompt), list(prompt) + y))
    if hashlib.sha256(json.dumps(prompts).encode()).hexdigest() != meta["prompt_sha256"]:
        raise ValueError(f"{path}: prompt token mismatch")
    if sum(len(ids) - p for p, ids in rows) != meta["output_tokens"]:
        raise ValueError(f"{path}: output token count mismatch")
    return rows


def batches(rows):
    rows.sort(key=lambda row: -len(row[1]))
    start = 0
    while start < len(rows):
        size = max(1, min(16, 16384 // len(rows[start][1])))
        yield rows[start:start + size]
        start += size


@torch.inference_mode()
def count(model, rows, chunk=1536):
    """Return mismatches with penalty, raw mismatches and response tokens."""
    device = model.device
    width = max(len(ids) - 1 for _, ids in rows)
    # Causal attention cannot see right padding. Never score padded positions.
    x = torch.tensor([ids[:-1] + [0] * (width + 1 - len(ids)) for _, ids in rows], device=device)
    hidden = model.model(input_ids=x, use_cache=False).last_hidden_state
    steps = torch.arange(width, device=device, dtype=torch.int32)
    first = steps.new_full((len(rows), model.config.vocab_size), width)
    # Canary's generated_penalty excludes the original prompt.
    starts = steps.new_tensor([p for p, _ in rows])[:, None]
    positions = torch.where(steps >= starts, steps, width)
    first.scatter_reduce_(1, x, positions, reduce="amin")
    totals = torch.zeros(3, dtype=torch.long, device=device)
    tokens = 0
    for i, (p, ids) in enumerate(rows):
        # The last prompt state predicts y[0]. At t only ids[:t+1] are visible.
        for lo in range(p - 1, len(ids) - 1, chunk):
            hi = min(lo + chunk, len(ids) - 1)
            target = torch.tensor(ids[lo + 1:hi + 1], device=device)
            logits = model.lm_head(hidden[i, lo:hi]).float()
            seen = first[i] <= steps[lo:hi, None]
            adjusted = torch.where(seen, torch.where(logits > 0, logits / 1.15, logits * 1.15), logits)
            peak, pred = adjusted.max(-1)
            totals[0] += (pred != target).sum()
            totals[1] += (logits.argmax(-1) != target).sum()
            totals[2] += (~torch.isfinite(peak)).sum()
            tokens += hi - lo
            del logits, adjusted, seen
    errors, raw, invalid = totals.tolist()
    if invalid:
        raise ValueError("Non-finite next-token scores")
    return errors, raw, tokens


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outputs", nargs="+", type=Path, help="Pure LLM test JSONL files")
    args = parser.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    work = Path(os.environ["CANARY_WORK"])
    model_dir = work / "models/Qwen3-0.6B"
    root = work / "benchmarks/balanced20_v1/development"
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    runs = defaultdict(list)
    for path in args.outputs:
        meta = json.loads(Path(str(path) + ".summary.json").read_text())
        runs[meta["dataset"]].append((path, meta))

    model = AutoModelForCausalLM.from_pretrained(
        model_dir, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa",
    ).to("cuda").eval()
    writer = csv.writer(sys.stdout)
    writer.writerow(["dataset", "questions", "tokens", "disagreements", "disagreement_pct",
                     "agreement_pct", "raw_disagreement_pct"])
    for task, shards in runs.items():
        layout = sorted((m["num_shards"], m["shard_index"]) for _, m in shards)
        if layout != [(len(shards), i) for i in range(len(shards))]:
            raise ValueError(f"{task}: supply each test shard exactly once")
        if len({(m["context_window"], m["engine"]["model"]) for _, m in shards}) != 1:
            raise ValueError(f"{task}: mixed contexts or LLMs")
        rows = []
        for path, meta in shards:
            rows.extend(load_shard(path, tokenizer, root, meta))
        errors, raw, n = map(sum, zip(*(count(model, b) for b in batches(rows))))
        writer.writerow([task, len(rows), n, errors, f"{100*errors/n:.4f}",
                         f"{100*(n-errors)/n:.4f}", f"{100*raw/n:.4f}"])
        sys.stdout.flush()


if __name__ == "__main__":
    main()
