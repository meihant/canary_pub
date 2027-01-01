"""Shared vLLM inference, measurement and grading for the two entry points."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from copy import deepcopy
from pathlib import Path
from tools.evaluation import DATA, grade
from tools.canary.kv_budget import needs_uniform_kv, resolve_budget
from tools.canary.data import sha256 as sha
from tools.canary.inference_metrics import (
    generation_stats,
    measure_generation,
    save_summary,
)

CONTEXT = 8192
PENALTY = 1.15


def parser(description, *, context_window=CONTEXT):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--output", required=True, type=Path, help="JSONL predictions")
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
    group = p.add_mutually_exclusive_group()
    group.add_argument("--calibrate-deciles", action="store_true", help="Write validation-only P10 to P90 cutoffs to --output")
    group.add_argument("--deciles", type=Path, help="Use frozen router cutoffs with --threshold 0.1 to 0.9")
    p.add_argument(
        "--max-num-seqs",
        "--max-num-seq",
        "--max_num_seq",
        "--max_num_seqs",
        type=int,
        default=16,
    )
    p.add_argument(
        "--max-num-batched-tokens",
        "--max-new-batch-token",
        "--max_new_batch_token",
        type=int,
        default=32768,
    )
    p.add_argument(
        "--kv-cache-memory-bytes",
        type=int,
        help="Override the default pair budget (90%% of device memory less both BF16 weights, rounded down to GiB)",
    )
    p.add_argument(
        "--context-window", type=int, default=context_window,
        help=f"Maximum tokens per request including the prompt and thinking (default: {context_window})",
    )
    p.add_argument("--limit", type=int)
    p.add_argument("--num-shards", type=int, default=1, help="Interleave test examples across this many independent jobs")
    p.add_argument("--shard-index", type=int, default=0, help="Zero-based job index. Use a separate --output for each shard")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--defer-grading", action="store_true", help="Save generations and timing for a later CPU grading job")
    mode.add_argument("--grade-only", action="store_true", help="Verify and grade a saved run without loading models")
    p.add_argument("--grading-workers", type=int, default=1, help="CPU processes for --grade-only")
    p.add_argument(
        "--smoke", action="store_true", help="Only run the untimed validation warmup"
    )
    p.add_argument("--eager", action="store_true")
    p.add_argument(
        "--max-cudagraph-capture-size",
        type=int,
        help="Maximum captured token count",
    )
    p.add_argument(
        "--queued-flush-positions",
        type=int,
        help="Flush after this many queued input positions",
    )
    p.add_argument(
        "--queued-wait-rounds",
        type=int,
        help="Maximum extra small-model rounds before flushing",
    )
    p.add_argument(
        "--reuse-penalty-buffer",
        action="store_true",
        help="Reuse a staging buffer for accepted output tokens",
    )
    p.add_argument(
        "--large-batch-stats",
        action="store_true",
        help="Count LLM forwards and scheduled positions after warmup",
    )
    p.add_argument(
        "--incremental-penalty",
        action="store_true",
        help="Track generated token membership on the GPU (synchronous greedy)",
    )
    return p


def validate(p, a):
    for key in (
        "max_cudagraph_capture_size",
        "queued_flush_positions",
        "queued_wait_rounds",
    ):
        value = getattr(a, key)
        if value is not None and value < 1:
            p.error("--" + key.replace("_", "-") + " must be positive")
    if a.max_cudagraph_capture_size is not None:
        if a.eager or a.max_cudagraph_capture_size > a.max_num_batched_tokens:
            p.error("Graph capture needs graph mode and a size within the batch budget")
    if a.incremental_penalty and a.reuse_penalty_buffer:
        p.error("Select one penalty implementation")
    if not 0 <= a.threshold <= 1:
        p.error("--threshold must be in [0,1]")
    if (
        not 1 <= a.max_num_seqs <= a.max_num_batched_tokens
        or not 1 <= a.context_window <= a.max_num_batched_tokens
    ):
        p.error(
            "context window and max_num_seqs must be positive and fit the batch token budget"
        )
    if not 0 <= a.shard_index < a.num_shards:
        p.error("Require 0 <= --shard-index < --num-shards")
    if a.grading_workers < 1 or (a.grading_workers > 1 and not a.grade_only):
        p.error("Multiple grading workers require --grade-only and a positive count")
    if a.smoke and (a.grade_only or a.defer_grading):
        p.error("--smoke cannot be combined with deferred or standalone grading")
    if a.limit is not None and a.limit < 1:
        p.error("--limit must be positive")
    if a.kv_cache_memory_bytes is not None and a.kv_cache_memory_bytes <= 0:
        p.error("KV cache budget must be positive")
    if a.deciles or a.calibrate_deciles:
        from tools.canary.deciles import validate as validate_deciles
        validate_deciles(p, a)
    return a


def engine_options(a, model, *, router_type=None):
    options = {
        "model": model,
        "dtype": "bfloat16",
        "seed": 42,
        "tensor_parallel_size": 1,
        "block_size": 16,
        "max_model_len": a.context_window,
        "max_num_seqs": a.max_num_seqs,
        "max_num_batched_tokens": a.max_num_batched_tokens,
        "kv_cache_memory_bytes": a.kv_cache_memory_bytes,
        "enable_chunked_prefill": False,
        "async_scheduling": False,
        "enable_prefix_caching": False,
        "generation_config": "vllm",
        "disable_log_stats": False,  # Request timing for TTFT and TPOT.
        "distributed_executor_backend": "uni",
        "enforce_eager": a.eager,
    }
    if a.max_cudagraph_capture_size is not None:
        options["max_cudagraph_capture_size"] = a.max_cudagraph_capture_size
    if router_type:
        from vllm_dual.config import DualModelConfig

        # Hybrid eviction can free small-model pages while the queued large
        # model still needs its entire history. Account for full blocks on
        # both sides so the scheduler can preempt before either pool runs out.
        if needs_uniform_kv(a.small_model, a.large_model):
            options["disable_hybrid_kv_cache_manager"] = True
        queue = {
            "queued_flush_positions": a.queued_flush_positions,
            "queued_wait_rounds": a.queued_wait_rounds,
        }
        queue.update({name: True for name in a.duo_switches if getattr(a, name)})
        if a.reuse_penalty_buffer or a.incremental_penalty:
            queue["incremental_penalty"] = a.incremental_penalty
        if "auto_split_kv_cache" not in DualModelConfig.__dataclass_fields__:
            raise RuntimeError(
                "Update --runtime to the latest vLLM-Duo v1.4 checkout "
                "with automatic KV cache splitting"
            )
        missing = queue.keys() - DualModelConfig.__dataclass_fields__.keys()
        if missing:
            raise ValueError(f"Unsupported vLLM-Duo options: {sorted(missing)}")

        dual = DualModelConfig(
            enabled=True,
            large_model=a.large_model,
            mode="lazy",
            sync_forward_enabled=True,
            queue_large=True,
            merge_route_readback=True,
            router_type=router_type,
            router_source=str(a.router_source.resolve()) if a.router_source else None,
            router_checkpoint=str(a.checkpoint.resolve()) if a.checkpoint else None,
            router_large_threshold=a.threshold,
            auto_split_kv_cache=True,
            trace_path=None,
            **queue,
        )
        options.update(
            worker_cls="vllm_dual.worker.DualWorker",
            scheduler_cls="vllm_dual.scheduler.DualScheduler",
            additional_config={"dual_model": dual.to_dict()},
        )
    return options


def generated_penalty(runner, public, capacity=None, *, context_window=CONTEXT):
    """Penalize only accepted output, including tokens before the first LLM call."""
    import numpy as np
    import torch

    # Synchronous sampling consumes this transfer before the next batch.
    # Keep separate buffers for the public and private sampler.
    storage = np.empty(capacity * (context_window + 1), dtype=np.int64) if capacity else None
    factor = None

    def apply(logits, sampling_metadata, output_token_ids):
        nonlocal factor
        batch = runner.input_batch
        requests = [public.requests[rid] for rid in batch.req_ids]
        lengths = [len(req.output_token_ids) for req in requests]
        width = max(lengths, default=0)
        if not width:
            return logits
        # The private runner may consider earlier SLM outputs part of its
        # prompt. Slice its dense history at the original public boundary.
        if storage is None:
            ids = np.zeros((len(requests), width), dtype=np.int64)
        else:
            packed = storage[: len(requests) * (width + 1)].reshape(
                len(requests), width + 1
            )
            packed[:, 0] = lengths
            ids = packed[:, 1:]
        for i, (request, n) in enumerate(zip(requests, lengths)):
            if n:
                start = len(request.prompt_token_ids)
                ids[i, :n] = batch.token_ids_cpu[i, start : start + n]
                ids[i, n:] = ids[i, 0]
            elif storage is not None:
                ids[i, :] = 0
        if storage is None:
            indices = torch.from_numpy(ids).to(logits.device, non_blocking=True)
            factors = torch.tensor(
                [PENALTY if n else 1.0 for n in lengths],
                device=logits.device,
                dtype=logits.dtype,
            )[:, None]
        else:
            data = torch.from_numpy(packed).to(logits.device, non_blocking=True)
            indices = data[:, 1:]
            if (
                factor is None
                or factor.dtype != logits.dtype
                or factor.device != logits.device
            ):
                factor = logits.new_tensor([PENALTY])
            factors = torch.where(data[:, :1] > 0, factor, 1.0)
        values = logits.gather(1, indices)
        # Gather before writing. Duplicates all receive the same value once.
        return logits.scatter_(
            1, indices, torch.where(values > 0, values / factors, values * factors)
        )

    runner.sampler.apply_penalties = apply


def worker_for(llm, dual):
    core = llm.llm_engine.engine_core.engine_core
    # vLLM's scheduler needs a matching counter when tracking request latency.
    if dual and core.scheduler.log_stats:
        cache = core.scheduler.kv_cache_manager
        if not cache.log_stats:
            from vllm.v1.metrics.stats import PrefixCacheStats

            cache.prefix_cache_stats = PrefixCacheStats()
            cache.log_stats = True
    return core.model_executor.driver_worker.worker


def install_penalties(worker, a, fallback, *, dual, use_native=False):
    public = worker.model_runner
    capacity = a.max_num_seqs if a.reuse_penalty_buffer else None
    runners = [public]
    if dual:
        runners.append(worker.large_model_runner)
    if use_native or a.incremental_penalty:
        if use_native:
            from vllm_dual.incremental_penalty import IncrementalPenalty

            a.incremental_penalty = True
            kwargs = {}
            if isinstance(getattr(worker, "shared_text_vocab", None), int):
                kwargs["text_vocab"] = worker.shared_text_vocab
            penalty = IncrementalPenalty(
                public, a.max_num_seqs, include_prompt=False, **kwargs
            )
        else:
            from tools.canary.incremental_penalty import IncrementalPenalty

            penalty = IncrementalPenalty(public, a.max_num_seqs, PENALTY)
        for runner in runners:
            penalty.install(runner)
    else:
        for runner in runners:
            fallback(runner, public, capacity, context_window=getattr(a, "context_window", CONTEXT))


def count_routes(router):
    counts = Counter()
    commit = router.commit

    def count(rid, index, route):
        commit(rid, index, route)
        counts[rid] += int(route)

    router.commit = count
    return counts


def prepare(rows, tokenizer, cap=None, *, context_window=CONTEXT):
    from vllm import SamplingParams

    prompts, params = [], []
    for row in rows:
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": row["problem"]}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        budget = context_window - len(ids)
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


def run(
    a, validation, test, engine_options, install_hooks, *, dual=True, large_only=False
):
    if a.grade_only:
        return grade_saved(a, test)
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    sys.path.insert(0, str(a.runtime.resolve()))
    import torch
    import vllm
    import vllm_dual
    from transformers import AutoTokenizer

    for module in (vllm, vllm_dual):
        if not Path(module.__file__).resolve().is_relative_to(a.runtime.resolve()):
            raise RuntimeError(f"Wrong runtime: {module.__file__}")
    tokenizer = AutoTokenizer.from_pretrained(
        a.large_model if large_only else a.small_model, local_files_only=True
    )
    warm = prepare(validation[: a.max_num_seqs], tokenizer, 64, context_window=a.context_window)
    budget = resolve_budget(a)
    print("KV budget", budget, flush=True)
    options = engine_options(a)
    # vLLM adds live ModelConfig objects to the nested speculative settings.
    llm = vllm.LLM(**deepcopy(options))
    counts = install_hooks(llm, a)
    if "speculative_config" in options:
        # A loaded drafter alone does not prove the scheduler consumed drafts.
        verified = Counter()

        def observe(module, args, kwargs):
            metadata = kwargs["metadata"] if "metadata" in kwargs else args[0]
            verified["tokens"] += sum(metadata.num_draft_tokens)

        runner = worker_for(llm, dual=False).model_runner
        runner.rejection_sampler.register_forward_pre_hook(observe, with_kwargs=True)
        for param in warm[1]:
            param.extra_args = {"draft_aware_penalty": True}
    warm_outputs = llm.generate(*warm, use_tqdm=False)
    if len(warm_outputs) != len(warm[0]) or not all(
        o.outputs[0].token_ids for o in warm_outputs
    ):
        raise RuntimeError("GPU validation smoke failed")
    if dual and set(counts) != {o.request_id for o in warm_outputs}:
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
    if "speculative_config" in options:
        print("Warmup verified draft tokens", verified["tokens"], flush=True)
        if a.smoke and not verified["tokens"]:
            raise RuntimeError("Speculative smoke did not verify any draft tokens")
        verified.clear()
    if a.smoke:
        return
    prompts, params = prepare(test, tokenizer, context_window=a.context_window)
    if "speculative_config" in options:
        for param in params:
            param.extra_args = {"draft_aware_penalty": True}
    counts.clear()
    if a.large_batch_stats:
        from tools.canary.large_batch_stats import LargeBatchStats

        worker = (
            llm.llm_engine.engine_core.engine_core.model_executor.driver_worker.worker
        )
        stats = LargeBatchStats(worker.large_model_runner if dual else worker.model_runner)
    with measure_generation(torch.cuda) as timing:
        results = llm.generate(prompts, params, use_tqdm=True)
    records = []
    for row, result in zip(test, results, strict=True):
        sample = result.outputs[0]
        tokens = list(sample.token_ids)
        if not tokens or sample.finish_reason not in ("stop", "length"):
            raise RuntimeError(f"Invalid completion: {row['id']}")
        large = len(tokens) if large_only else 0
        if dual:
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
    summary = {
        "split": getattr(a, "split", "test"),
        **getattr(a, "validation_info", {}),
        **generation_stats(
            prompts, results, records, timing,
            latency_path=Path(str(a.output) + ".latencies.csv"),
        ),
        "max_num_seqs": a.max_num_seqs,
        "max_num_batched_tokens": a.max_num_batched_tokens,
        "max_cudagraph_capture_size": a.max_cudagraph_capture_size,
        "queued_flush_positions": a.queued_flush_positions,
        "queued_wait_rounds": a.queued_wait_rounds,
        "kv_budget": budget,
        "kv_cache_gib": a.kv_cache_memory_bytes / 2**30,
        "large_batch_stats_enabled": a.large_batch_stats,
        **{name: getattr(a, name) for name in getattr(a, "duo_switches", ())},
        "dataset": a.dataset,
        "release": DATA["version"],
        ("validation_sha256" if getattr(a, "split", "test") == "validation"
         else "test_sha256"): sha(a.input_jsonl),
        "num_shards": a.num_shards,
        "shard_index": a.shard_index,
        "output_sha256": sha(a.output),
        "prompt_sha256": hashlib.sha256(json.dumps(prompts).encode()).hexdigest(),
        "router": a.router,
        "threshold": a.threshold if dual else None,
        "checkpoint_sha256": sha(a.checkpoint) if a.checkpoint else None,
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "vllm": vllm.__version__,
        "engine": options,
        "repetition_penalty": PENALTY,
        "reuse_penalty_buffer": a.reuse_penalty_buffer,
        "incremental_penalty": a.incremental_penalty,
        "context_window": a.context_window,
        "thinking": True,
        "temperature": 0,
    }
    if "speculative_config" in options:
        summary["verified_draft_tokens"] = verified["tokens"]
        if not verified["tokens"]:
            raise RuntimeError("No speculative draft tokens verified during measurement")
    if getattr(a, "deciles", None):
        summary["deciles"] = a.decile_info
    if a.large_batch_stats:
        summary["large_batch_stats"] = stats.summary(summary["output_tokens"])
        stats.save(Path(str(a.output) + ".large_batches.csv"))
    summary["grading_complete"] = False
    save_summary(a.output, summary)
    if a.defer_grading:
        print(json.dumps(summary, indent=2))
        return
    return finish_grading(a, test, records, summary)


def grade_saved(a, test):
    """Check saved provenance before invoking any grader, including code tests."""
    summary = json.loads(Path(str(a.output) + ".summary.json").read_text())
    expected = {
        "release": DATA["version"],
        "dataset": a.dataset,
        "router": a.router,
        "threshold": None if a.router in ("slm", "llm") else a.threshold,
        "test_sha256": sha(a.input_jsonl),
        "num_shards": a.num_shards,
        "shard_index": a.shard_index,
        "questions": len(test),
        "output_sha256": sha(a.output),
    }
    if summary.get("split", "test") != "test":
        raise ValueError("Timing runs cannot be graded")
    if getattr(a, "draft_tokens", None) is not None:
        spec = summary["engine"]["speculative_config"]
        if spec["method"] != a.router or spec["num_speculative_tokens"] != a.draft_tokens:
            raise ValueError("Saved run differs at speculative_config")
    if summary.get("context_window", CONTEXT) != getattr(a, "context_window", CONTEXT):
        raise ValueError("Saved run differs at context_window")
    if summary.get("deciles") != getattr(a, "decile_info", None):
        raise ValueError("Saved run differs at deciles")
    for key, value in expected.items():
        if key not in summary or summary[key] != value:
            raise ValueError(f"Saved run differs at {key}")
    with a.output.open() as stream:
        records = [json.loads(line) for line in stream]
    if [r["id"] for r in records] != [row["id"] for row in test]:
        raise ValueError("Saved output IDs do not match the requested split")
    return finish_grading(a, test, records, summary)


def finish_grading(a, test, records, summary):
    summary.update(grade(a, test, records))
    if "correct" in summary:
        summary["correct_per_second"] = summary["correct"] / summary["seconds"]
        summary["unknown_rate"] = summary["unknown"] / summary["questions"]
    summary["grading_complete"] = True
    save_summary(a.output, summary)
    print(json.dumps(summary, indent=2))
