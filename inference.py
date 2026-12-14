"""Evaluate six vLLM-Duo v1.4 routers or either model on frozen Canary tests."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EVAL = ROOT / "hf_eval"
DATA = json.loads((ROOT / "train/configs/benchmark_default.json").read_text())
ROUTERS = ("canary", "entropy", "r2r", "citer", "collm", "comb_jellies")
ALIASES = {
    "small": "slm",
    "large": "llm",
    "native_margin": "canary",
    "canary_native_three_margin": "canary",
}
CONTEXT = 8192
PENALTY = 1.15


def args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path, help="JSONL predictions")
    p.add_argument(
        "--router", choices=(*ROUTERS, "slm", "llm", *ALIASES), default="canary"
    )
    p.add_argument("--dataset", choices=tuple(DATA["counts"]), default="gsm8k")
    p.add_argument(
        "--benchmark-root", type=Path, help="balanced20_v1 development directory"
    )
    p.add_argument("--gold-dir", type=Path)
    p.add_argument("--grading-env", type=Path, default=Path(sys.prefix))
    p.add_argument("--small-model", required=True)
    p.add_argument("--large-model", required=True)
    p.add_argument(
        "--runtime",
        type=Path,
        required=True,
        help="vllm-duo v1.4 source directory with native extensions",
    )
    p.add_argument("--router-source", "--adapter-dir", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--threshold", type=float)
    p.add_argument(
        "--max-num-seqs", "--max-num-seq", "--max_num_seq", type=int, default=128
    )
    p.add_argument(
        "--max-num-batched-tokens",
        "--max-new-batch-token",
        "--max_new_batch_token",
        type=int,
        default=32768,
    )
    p.add_argument("--kv-cache-memory-bytes", type=int)
    p.add_argument("--limit", type=int)
    p.add_argument(
        "--smoke", action="store_true", help="Only run the untimed validation warmup"
    )
    p.add_argument("--eager", action="store_true")
    a = p.parse_args(argv)
    a.router = ALIASES.get(a.router, a.router)
    if a.threshold is None:
        a.threshold = 0.5 if a.router == "comb_jellies" else 0.2
    if not 0 <= a.threshold <= 1:
        p.error("--threshold must be in [0,1]")
    if (
        not 1 <= a.max_num_seqs <= a.max_num_batched_tokens
        or a.max_num_batched_tokens < CONTEXT
    ):
        p.error(
            "batch token budget must cover both the context (8192) and max_num_seqs"
        )
    if a.limit is not None and a.limit < 1:
        p.error("--limit must be positive")
    if a.checkpoint and a.router in ("slm", "llm", "collm", "entropy"):
        p.error(f"{a.router} does not use a router checkpoint")
    if a.router == "canary":
        a.router_source = a.router_source or ROOT
        a.checkpoint = a.checkpoint or ROOT / "checkpoints/native_three_margin.pt"
    if a.router in ("r2r", "citer", "comb_jellies") and not a.checkpoint:
        p.error(f"{a.router} needs --checkpoint")
    if a.router == "comb_jellies" and not a.router_source:
        p.error("comb_jellies needs --router-source")
    if a.kv_cache_memory_bytes is None:
        a.kv_cache_memory_bytes = (12 if a.router in ("citer", "collm") else 56) << 30
    if a.kv_cache_memory_bytes <= 0:
        p.error("KV cache budget must be positive")
    return a


def inputs(a):
    sys.path.insert(0, str(EVAL))
    from default_data import apply_defaults
    from evaluate import rows

    a.task = a.dataset
    a.policy = a.router
    a.input_jsonl = a.calibration_jsonl = None
    apply_defaults(a)
    test = rows(a.input_jsonl)
    if len(test) != DATA["counts"][a.task]["test"] or len(
        {r["id"] for r in test}
    ) != len(test):
        raise ValueError("Unexpected test membership")
    return rows(a.calibration_jsonl), test[: a.limit]


def engine_options(a):
    options = {
        "model": a.large_model if a.router == "llm" else a.small_model,
        "dtype": "bfloat16",
        "seed": 42,
        "tensor_parallel_size": 1,
        "block_size": 16,
        "max_model_len": CONTEXT,
        "max_num_seqs": a.max_num_seqs,
        "max_num_batched_tokens": a.max_num_batched_tokens,
        "kv_cache_memory_bytes": a.kv_cache_memory_bytes,
        "enable_chunked_prefill": False,
        "async_scheduling": False,
        "enable_prefix_caching": False,
        "generation_config": "vllm",
        "distributed_executor_backend": "uni",
        "enforce_eager": a.eager,
    }
    if a.router in ROUTERS:
        from vllm_dual.config import DualModelConfig

        span = a.router == "comb_jellies"
        # Split the cache in proportion to the two Qwen3 layer counts.
        small = (
            a.kv_cache_memory_bytes
            * 28
            // (28 + (64 if a.router in ("collm", "citer") else 36))
        )
        dual = DualModelConfig(
            enabled=True,
            large_model=a.large_model,
            mode="lazy",
            sync_forward_enabled=True,
            queue_large=True,
            merge_route_readback=not span,
            router_type="canary_native_three_margin"
            if a.router == "canary"
            else a.router,
            router_source=str(a.router_source.resolve()) if a.router_source else None,
            router_checkpoint=str(a.checkpoint.resolve()) if a.checkpoint else None,
            router_large_threshold=0.5 if span else a.threshold,
            small_kv_cache_bytes=small,
            large_kv_cache_bytes=a.kv_cache_memory_bytes - small,
            trace_path=None,
        )
        options.update(
            worker_cls="vllm_dual.worker.DualWorker",
            scheduler_cls="vllm_dual.scheduler.DualScheduler",
            additional_config={"dual_model": dual.to_dict()},
        )
    return options


def generated_penalty(runner, public):
    """Penalize only accepted output, including tokens before the first LLM call."""
    import numpy as np
    import torch

    def apply(logits, sampling_metadata, output_token_ids):
        batch = runner.input_batch
        requests = [public.requests[rid] for rid in batch.req_ids]
        lengths = [len(req.output_token_ids) for req in requests]
        width = max(lengths, default=0)
        if not width:
            return logits
        # The private runner may consider earlier SLM outputs part of its
        # prompt. Slice its dense history at the original public boundary.
        ids = np.zeros((len(requests), width), dtype=np.int64)
        for i, (request, n) in enumerate(zip(requests, lengths)):
            if n:
                start = len(request.prompt_token_ids)
                ids[i, :n] = batch.token_ids_cpu[i, start : start + n]
                ids[i, n:] = ids[i, 0]
        indices = torch.from_numpy(ids).to(logits.device, non_blocking=True)
        values = logits.gather(1, indices)
        factors = torch.tensor(
            [PENALTY if n else 1.0 for n in lengths],
            device=logits.device,
            dtype=logits.dtype,
        )[:, None]
        # Gather before writing. Duplicates all receive the same value once.
        return logits.scatter_(
            1, indices, torch.where(values > 0, values / factors, values * factors)
        )

    runner.sampler.apply_penalties = apply


def install_hooks(llm, a):
    worker = llm.llm_engine.engine_core.engine_core.model_executor.driver_worker.worker
    public = worker.model_runner
    generated_penalty(public, public)
    counts = Counter()
    if a.router in ROUTERS:
        generated_penalty(worker.large_model_runner, public)
        router = worker.grpo_router
        if a.router == "comb_jellies" and a.threshold != 0.5:
            forward = router.policy.forward_from_features

            def thresholded(*args, **kwargs):
                logits, lengths, features = forward(*args, **kwargs)
                # Keep the original conditional length head and span state.
                probs = logits.softmax(-1)
                scores = probs.clone()
                scores[:, 0] = a.threshold
                return scores, lengths, features

            router.policy.forward_from_features = thresholded
        commit = router.commit

        def count(rid, index, route):
            commit(rid, index, route)
            counts[rid] += int(route)

        router.commit = count
    return counts


def prepare(rows, tokenizer, cap=None):
    from vllm import SamplingParams

    prompts, params = [], []
    for row in rows:
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": row["problem"]}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        budget = CONTEXT - len(ids)
        if budget <= 0:
            raise ValueError(f"Prompt {row['id']} exceeds Canary's context window")
        prompts.append({"prompt_token_ids": list(ids)})
        params.append(
            SamplingParams(
                temperature=0,
                top_p=1,
                top_k=-1,
                repetition_penalty=PENALTY,
                max_tokens=min(cap, budget) if cap else budget,
                seed=42,
                skip_special_tokens=False,
            )
        )
    return prompts, params


def run(a, validation, test):
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    sys.path.insert(0, str(a.runtime.resolve()))
    import torch
    import vllm
    import vllm_dual
    from evaluate import save, sha
    from transformers import AutoTokenizer

    for module in (vllm, vllm_dual):
        if not Path(module.__file__).resolve().is_relative_to(a.runtime.resolve()):
            raise RuntimeError(f"Wrong runtime: {module.__file__}")
    tokenizer = AutoTokenizer.from_pretrained(a.small_model, local_files_only=True)
    warm = prepare(validation[: a.max_num_seqs], tokenizer, 64)
    prompts, params = prepare(test, tokenizer)
    options = engine_options(a)
    llm = vllm.LLM(**options)
    counts = install_hooks(llm, a)
    warm_outputs = llm.generate(*warm, use_tqdm=False)
    if len(warm_outputs) != len(warm[0]) or not all(
        o.outputs[0].token_ids for o in warm_outputs
    ):
        raise RuntimeError("GPU validation smoke failed")
    if a.router in ROUTERS and set(counts) != {o.request_id for o in warm_outputs}:
        raise RuntimeError(
            f"Unexpected request IDs: {list(counts)[:2]}, {warm_outputs[0].request_id}"
        )
    print(
        "GPU smoke passed",
        len(warm_outputs),
        "requests, routed LLM tokens",
        sum(counts.values()),
        flush=True,
    )
    if a.smoke:
        return
    counts.clear()
    torch.cuda.synchronize()
    start = time.perf_counter()
    results = llm.generate(prompts, params, use_tqdm=True)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    records = []
    for row, result in zip(test, results, strict=True):
        sample = result.outputs[0]
        tokens = list(sample.token_ids)
        if not tokens or sample.finish_reason not in ("stop", "length"):
            raise RuntimeError(f"Invalid completion: {row['id']}")
        large = len(tokens) if a.router == "llm" else 0
        if a.router in ROUTERS:
            if result.request_id not in counts:
                raise RuntimeError(f"Missing route count: {result.request_id}")
            large = counts[result.request_id]
        records.append(
            {
                "id": row["id"],
                "output": sample.text,
                "output_token_ids": tokens,
                "finish_reason": sample.finish_reason,
                "large_tokens": large,
            }
        )
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("w") as out:
        for record in records:
            print(json.dumps(record, ensure_ascii=False), file=out)
    total = sum(len(r["output_token_ids"]) for r in records)
    large = sum(r["large_tokens"] for r in records)
    n = len(records)
    summary = {
        "dataset": a.dataset,
        "release": DATA["version"],
        "test_sha256": sha(a.input_jsonl),
        "prompt_sha256": hashlib.sha256(json.dumps(prompts).encode()).hexdigest(),
        "router": a.router,
        "threshold": a.threshold if a.router in ROUTERS else None,
        "checkpoint_sha256": sha(a.checkpoint) if a.checkpoint else None,
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "vllm": vllm.__version__,
        "engine": options,
        "repetition_penalty": PENALTY,
        "context_window": CONTEXT,
        "thinking": True,
        "temperature": 0,
        "questions": n,
        "seconds": seconds,
        "questions_per_second": n / seconds,
        "output_tokens": total,
        "output_tokens_per_second": total / seconds,
        "mean_output_tokens": total / n,
        "large_tokens": large,
        "large_token_ratio": large / total,
        "length_finishes": sum(r["finish_reason"] == "length" for r in records),
    }
    path = Path(str(a.output) + ".summary.json")
    summary["truncation_rate"] = summary["length_finishes"] / n
    save(path, summary)
    summary.update(grade(a, test, records))
    if "correct" in summary:
        summary["correct_per_second"] = summary["correct"] / seconds
    save(path, summary)
    print(json.dumps(summary, indent=2))


def grade(a, test, records):
    from evaluate import code_gold, load_code, read, sha

    load_code(EVAL, read(EVAL / "configs/tasks.json")["tasks"][a.dataset])
    from scripts import cross_task_grading, stratos_grading

    stratos_grading.STUDY = a.output.resolve().parent
    stratos_grading.DATA = EVAL / "third_party"
    stratos_grading.ENV = a.grading_env.expanduser().resolve()
    grader = (
        cross_task_grading.grade
        if a.dataset in ("gsm8k", "ifeval")
        else stratos_grading.grade_row
    )
    grades = []
    with Path(str(a.output) + ".grades.jsonl").open("w") as out:
        for row, record in zip(test, records, strict=True):
            if row["id"] != record["id"]:
                raise ValueError("Mismatched example ID")
            if row.get("verifier", {}).get("gold_file"):
                gold = code_gold({"gold_dir": a.gold_dir}, row)
                if sha(gold) != row["verifier"]["gold_sha256"]:
                    raise ValueError("Code-test asset hash mismatch")
                row = dict(row, verifier=dict(row["verifier"], gold_file=str(gold)))
            result = grader(row, record["output"], record["finish_reason"])
            result.pop("gold", None)
            grades.append(result)
            print(json.dumps({"id": row["id"], "grade": result}), file=out)
    if a.dataset == "ifeval":
        flags = [flag for g in grades for flag in g["strict_instructions"]]
        return {
            "metric": "strict_instruction_accuracy",
            "score": sum(flags) / len(flags),
            "strict_instruction_accuracy": sum(flags) / len(flags),
            "strict_prompt_accuracy": sum(g["strict_prompt"] for g in grades)
            / len(grades),
        }
    correct = sum(g["status"] == "correct" for g in grades)
    return {
        "metric": "accuracy",
        "correct": correct,
        "unknown": sum(g["status"] == "unknown" for g in grades),
        "score": correct / len(grades),
        "accuracy": correct / len(grades),
    }


if __name__ == "__main__":
    a = args()
    run(a, *inputs(a))
