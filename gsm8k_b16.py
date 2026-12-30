#!/usr/bin/env python3
"""Run and compare Qwen3 0.6B / 32B on the complete GSM8K test split."""

import argparse
import csv
import hashlib
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORK = Path(os.environ.get("CANARY_WORK", ROOT / "work")).resolve()
DATA = WORK / "benchmarks/balanced20_v1/development"
ASSETS = WORK / "baseline_assets/gsm8k_06b_32b"
LARGE = WORK / "models/Qwen3-32B"
SMALL = WORK / "models/Qwen3-0.6B"
COLLM = ASSETS / "collm/CoLLM_Qwen3_0_6B"
THRESHOLDS = {"canary": 0.45, "citer": 0.915, "collm": 0.55, "r2r": 0.83}
DRAFTS = {"eagle3": 3, "suffix": 24}
DRAFT_MODEL = WORK / "models/Qwen3-32B-speculator.eagle3"
METHODS = ("llm", "slm", *THRESHOLDS, *DRAFTS)
HEADS = {
    "canary": ROOT / "checkpoints/native_margin_three_0.6_32B.pt",
    "citer": ASSETS / "citer/confidence_model.pth",
    "r2r": ASSETS / "r2r/default_router.pt",
}
FLAGS = (
    "incremental_penalty",
    "incremental_blocks",
    "reuse_packed_history",
    "compact_steps",
    "overlap_sampling",
)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def output_dir(batch):
    return Path(os.environ.get("GSM8K_OUTPUT", WORK / f"outputs/gsm8k_b{batch}_32b"))


def command(method, batch=16):
    args = [
        "baseline/inference.py",
        "--router",
        method,
        "--dataset",
        "gsm8k",
        "--runtime",
        WORK / "vllm-duo",
        "--benchmark-root",
        DATA,
        "--small-model",
        COLLM if method == "collm" else SMALL,
        "--large-model",
        LARGE,
        "--max-num-seqs",
        batch,
        "--context-window",
        32768,
        "--max-num-batched-tokens",
        32768,
        "--max-cudagraph-capture-size",
        1024,
        "--output",
        output_dir(batch) / f"{method}.jsonl",
    ]
    if method in DRAFTS:
        args.extend(["--draft-tokens", DRAFTS[method]])
        if method == "eagle3":
            args.extend(["--draft-model", DRAFT_MODEL])
    else:
        args.append("--incremental-penalty")
        if method != "slm":
            args.append("--large-batch-stats")
    if method in THRESHOLDS:
        args.extend(
            [
                "--threshold",
                THRESHOLDS[method],
                "--queued-flush-positions",
                256,
                "--queued-wait-rounds",
                4,
            ]
        )
        args.extend("--" + flag.replace("_", "-") for flag in FLAGS[1:])
    if method in HEADS:
        args.extend(["--checkpoint", HEADS[method]])
    return list(map(str, args))


def check(method, batch):
    from baseline import inference
    from tools.evaluation import inputs
    from vllm_dual.config import DualModelConfig

    a = inference.args(command(method, batch)[1:])
    validation, test = inputs(a)
    if (len(validation), len(test)) != (20, 1319):
        raise ValueError("Incomplete GSM8K release")
    for model in (a.small_model, a.large_model):
        if not (Path(model) / "config.json").is_file():
            raise FileNotFoundError(model)
    if a.checkpoint and not a.checkpoint.is_file():
        raise FileNotFoundError(a.checkpoint)
    options = inference.engine_options(a)
    if method in DRAFTS:
        spec = options["speculative_config"]
        if spec["method"] != method or spec["num_speculative_tokens"] != DRAFTS[method]:
            raise ValueError(f"Invalid draft settings for {method}")
        if method == "eagle3" and not (DRAFT_MODEL / "model.safetensors").is_file():
            raise FileNotFoundError(DRAFT_MODEL / "model.safetensors")
    if method in THRESHOLDS:
        cfg = DualModelConfig.from_additional_config(options["additional_config"])
        if cfg.router_large_threshold != THRESHOLDS[method] or not all(
            getattr(cfg, k) for k in FLAGS
        ):
            raise ValueError(f"Invalid routing options for {method}")
    print(method, f"B{batch}", "ready", flush=True)


def result(method, batch):
    path = output_dir(batch) / f"{method}.jsonl"
    row = json.loads(Path(str(path) + ".summary.json").read_text())
    if (
        row["dataset"] != "gsm8k"
        or row["router"] != method
        or row["split"] != "test"
        or row["questions"] != 1319
        or not row["grading_complete"]
        or row["threshold"] != THRESHOLDS.get(method)
        or row["test_sha256"] != digest(DATA / "tasks/gsm8k/test.jsonl")
        or row["output_sha256"] != digest(path)
        or row["incremental_penalty"] != (method not in DRAFTS)
        or (
            row["max_num_seqs"],
            row["max_num_batched_tokens"],
            row["context_window"],
            row["max_cudagraph_capture_size"],
        )
        != (batch, 32768, 32768, 1024)
    ):
        raise ValueError(f"Incomplete or incompatible run for {method}")
    engine = row["engine"]
    expected = LARGE if method == "llm" or method in DRAFTS else SMALL
    if method == "collm":
        expected = COLLM
    if method in DRAFTS:
        spec = engine["speculative_config"]
        if (spec["method"] != method or spec["num_speculative_tokens"] != DRAFTS[method]
                or row["verified_draft_tokens"] <= 0):
            raise ValueError(f"Invalid verified drafts for {method}")
        if method == "eagle3" and Path(spec["model"]).resolve() != DRAFT_MODEL.resolve():
            raise ValueError("Wrong EAGLE-3 draft model")
    if Path(engine["model"]).resolve() != expected.resolve():
        raise ValueError(f"Wrong primary model for {method}")
    if method in THRESHOLDS:
        cfg = engine["additional_config"]["dual_model"]
        if Path(cfg["large_model"]).resolve() != LARGE.resolve():
            raise ValueError(f"Wrong secondary model for {method}")
    if method in HEADS and row["checkpoint_sha256"] != digest(HEADS[method]):
        raise ValueError(f"Checkpoint changed for {method}")
    if method in THRESHOLDS and (
        (row["queued_flush_positions"], row["queued_wait_rounds"]) != (256, 4)
        or not all(row[name] for name in FLAGS)
    ):
        raise ValueError(f"Queue settings changed for {method}")
    if method == "llm" or method in THRESHOLDS:
        stats = row["large_batch_stats"]
        if (
            stats["capture_limit"] != 1024
            or stats["forwards"] <= 0
            or stats["positions"] < row["large_tokens"]
        ):
            raise ValueError(f"Invalid LLM counters for {method}")
    return row


def performance(row):
    """Keep request latency separate from batch throughput."""
    keys = (
        "questions_per_second", "correct_per_second", "mean_input_tokens",
        "mean_output_tokens", "p95_output_tokens", "truncation_rate",
        "aggregate_ms_per_output_token", "gpu_memory_peak_gib",
        "torch_peak_allocated_gib", "torch_peak_reserved_gib",
    )
    values = {key: row.get(key) for key in keys}
    for metric in ("ttft", "tpot", "ttpt", "e2e", "queue", "prefill", "prefill_per_input_token", "decode"):
        values[f"{metric}_requests"] = row[f"{metric}_requests"]
        for stat in ("mean", "p50", "p95", "p99"):
            key = f"{stat}_{metric}_ms"
            values[key] = row[key]
    return {k: round(v, 6) if isinstance(v, float) else v for k, v in values.items()}


def report(batch):
    rows = {m: result(m, batch) for m in METHODS}
    base = rows["llm"]
    table = []
    for method, row in rows.items():
        for key in (
            "prompt_sha256",
            "test_sha256",
            "gpu",
            "torch",
            "vllm",
            "kv_cache_gib",
            "temperature",
            "repetition_penalty",
            "grading_policy",
        ):
            if row[key] != base[key]:
                raise ValueError(f"Unmatched {key} for {method}")
        for key in ("dtype", "seed", "block_size", "tensor_parallel_size", "enforce_eager",
                    "enable_chunked_prefill", "enable_prefix_caching", "async_scheduling"):
            if row["engine"][key] != base["engine"][key]:
                raise ValueError(f"Unmatched engine setting {key} for {method}")
        stats = row.get("large_batch_stats", {})
        table.append(
            {
                "method": method,
                "max_num_seqs": batch,
                "threshold": row["threshold"],
                "draft_tokens": DRAFTS.get(method),
                "verified_draft_tokens": row.get("verified_draft_tokens"),
                "correct": row["correct"],
                "accuracy_pct": round(100 * row["score"], 3),
                "tokens_per_second": round(row["output_tokens_per_second"], 2),
                "speedup": round(
                    row["output_tokens_per_second"] / base["output_tokens_per_second"], 3
                ),
                "seconds": round(row["seconds"], 2),
                "output_tokens": row["output_tokens"],
                "llm_pct": None if method in DRAFTS else round(100 * row["large_token_ratio"], 3),
                "llm_tokens": None if method in DRAFTS else row["large_tokens"],
                "llm_forward_calls": None if method in DRAFTS else stats.get("forwards", 0),
                "llm_positions": None if method in DRAFTS else stats.get("positions", 0),
                "llm_positions_per_forward": round(stats["mean_positions"], 3) if stats else None,
                "llm_requests_per_forward": round(stats["mean_requests"], 3) if stats else None,
                "forwards_per_1k_tokens": None if method in DRAFTS else round(stats.get("forwards_per_1k_output", 0), 3),
                "retention_pct": round(100 * row["correct"] / base["correct"], 3),
                "q90": 10 * row["correct"] >= 9 * base["correct"],
                **performance(row),
            }
        )
    with (output_dir(batch) / "comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    print((output_dir(batch) / "comparison.csv").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "plan", "run", "smoke", "submit", "report"])
    parser.add_argument("method", nargs="?", choices=METHODS)
    parser.add_argument("--max-num-seqs", "--max_num_seq", type=int, default=16)
    a = parser.parse_args()
    batch = a.max_num_seqs
    if not 1 <= batch <= 32768:
        parser.error("--max-num-seqs must be between 1 and 32768")
    os.chdir(ROOT)
    sys.path.insert(0, str(WORK / "vllm-duo"))
    if a.action == "plan":
        for method in [a.method] if a.method else METHODS:
            print(shlex.join(["bash", "sweep.sh", "fixed", "run", method, "--max-num-seqs", str(batch)]))
        return
    if a.action == "report":
        return report(batch)
    if a.action == "submit":
        if a.method:
            parser.error("submit schedules the full comparison")
        output_dir(batch).mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["bash", "sweep.sh", "fixed", "check", "--max-num-seqs", str(batch)],
            check=True,
        )
        cmd = [
            "sbatch",
            "--parsable",
            "--account=" + os.environ.get("SWEEP_ACCOUNT", "ec403"),
            "--partition=accel",
            "--gpus=" + os.environ.get("SWEEP_GPUS", "a100_80:1"),
            "--nodes=1",
            "--ntasks=1",
            "--cpus-per-task=8",
            "--mem=" + os.environ.get("SWEEP_MEM", "64G"),
            "--time=" + os.environ.get("SWEEP_TIME", "12:00:00"),
            f"--job-name=gsm8k32-b{batch}",
            f"--array=0-{len(METHODS)-1}",
            f"--output={output_dir(batch)}/%A_%a.log",
            "--wrap",
            f"bash sweep.sh fixed run --max-num-seqs {batch}",
        ]
        print(shlex.join(cmd), flush=True)
        job = subprocess.check_output(cmd, text=True).strip().split(";")[0]
        (output_dir(batch) / f"submit-{job}.sh").write_text(shlex.join(cmd) + "\n")
        print(job)
        return
    if a.action == "check":
        for method in [a.method] if a.method else METHODS:
            check(method, batch)
        return
    if not a.method and "SLURM_ARRAY_TASK_ID" not in os.environ:
        parser.error("Select a method outside a Slurm array")
    method = a.method or METHODS[int(os.environ["SLURM_ARRAY_TASK_ID"])]
    check(method, batch)
    path = output_dir(batch) / f"{method}.jsonl"
    summary = Path(str(path) + ".summary.json")
    args = command(method, batch)
    if a.action == "smoke":
        args.append("--smoke")
    elif path.exists():
        if not summary.is_file():
            raise ValueError(f"Incomplete output without a summary: {path}")
        if not json.loads(summary.read_text())["grading_complete"]:
            args.append("--grade-only")
        else:
            result(method, batch)
            print("Already verified", path)
            return
    path.parent.mkdir(parents=True, exist_ok=True)
    replay = ["bash", "sweep.sh", "fixed", a.action, method, "--max-num-seqs", str(batch)]
    record = path.with_suffix(f".{a.action}.sh" if "--grade-only" not in args else ".grade.sh")
    record.write_text(
        f"export CANARY_WORK={shlex.quote(str(WORK))}\n"
        f"export GSM8K_OUTPUT={shlex.quote(str(path.parent))}\n"
        + shlex.join(replay) + "\n# " + shlex.join(["python", "-u", *args]) + "\n"
    )
    print(record.read_text(), flush=True)
    subprocess.run([sys.executable, "-u", *args], check=True)
    if a.action == "smoke":
        return
    row = result(method, batch)
    print(method, row["score"], row["output_tokens_per_second"], row.get("large_batch_stats"))


if __name__ == "__main__":
    main()
