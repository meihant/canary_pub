#!/usr/bin/env python3
"""Single entry point for vLLM dual-model baseline inference.

The engine and router adapters are supplied separately.  This keeps the
public entry point small while allowing the same command to run every router
checkpoint used by the evaluation tables.
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import hashlib
import json
import os
import sys
import time
from pathlib import Path


ROUTERS = {
    "native_margin": ("margin_v4", True),
    "native_standardized": ("native_three_standardized", False),
    "r2r": ("official_r2r", False),
    "margin_r2r300": ("native_three_margin_r2r300", False),
    "litecot_margin": ("native_litecot_margin", False),
    "citer": ("citer", False),
    "rstitch": ("rstitch", False),
    "random": ("random_absolute", False),
    "comb_jellies": ("comb_jellies", False),
    "collm": ("collm", False),
}


def args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True, help="JSONL rows or prompt-token rows")
    p.add_argument("--output", required=True, help="JSONL predictions")
    p.add_argument("--router", choices=("small", "large", *ROUTERS), default="native_margin")
    p.add_argument("--small-model", required=True)
    p.add_argument("--large-model", required=True)
    p.add_argument("--runtime", required=True, help="vllm-dual-engine checkout, v1.4")
    p.add_argument("--adapter-dir", help="directory containing raw/all router adapters")
    p.add_argument("--checkpoint")
    p.add_argument("--threshold", type=float, default=.2)
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--max-num-seqs", type=int, default=512)
    p.add_argument("--max-num-batched-tokens", type=int, default=32768)
    p.add_argument("--kv-cache-memory-bytes", type=int, default=56 << 30)
    p.add_argument("--small-kv-cache-bytes", type=int, default=24 << 30)
    p.add_argument("--large-kv-cache-bytes", type=int, default=32 << 30)
    p.add_argument("--repetition-penalty", type=float, default=1.15)
    p.add_argument("--limit", type=int)
    p.add_argument("--smoke", action="store_true", help="four rows, eager execution")
    return p.parse_args()


def read_rows(path, limit=None):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    return rows[:limit] if limit else rows


def install_adapters(adapter_dir, router):
    if not adapter_dir or router in ("small", "large", "native_margin"):
        return
    sys.path.insert(0, adapter_dir)
    if router == "r2r":
        from raw_adapter import install
    else:
        from all_router_adapter import install
    install()


def main():
    a = args()
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    os.environ.setdefault("CANARY_TRACE_MODE", "audit" if a.smoke else "summary")
    sys.path.insert(0, a.runtime)
    install_adapters(a.adapter_dir, a.router)
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    rows = read_rows(a.input, 4 if a.smoke else a.limit)
    tokenizer = AutoTokenizer.from_pretrained(a.small_model, local_files_only=True)
    prompts = []
    for row in rows:
        ids = row.get("prompt_token_ids")
        if ids is None:
            text = row.get("prompt", row.get("problem", row.get("question")))
            if text is None:
                raise ValueError("each row needs prompt_token_ids, prompt, problem, or question")
            ids = tokenizer.apply_chat_template(
                [{"role": "user", "content": text}],
                tokenize=True, add_generation_prompt=True, enable_thinking=True,
            )
        prompts.append({"prompt_token_ids": list(ids)})

    engine_model = a.large_model if a.router == "large" else a.small_model
    dual = a.router not in ("small", "large")
    engine = dict(
        model=engine_model, dtype="bfloat16", seed=42,
        max_model_len=a.max_model_len, max_num_seqs=4 if a.smoke else a.max_num_seqs,
        max_num_batched_tokens=a.max_num_batched_tokens,
        kv_cache_memory_bytes=a.kv_cache_memory_bytes,
        enable_chunked_prefill=False, async_scheduling=False,
        enable_prefix_caching=False, generation_config="vllm",
        distributed_executor_backend="uni", enforce_eager=a.smoke,
    )
    if dual:
        if a.router == "native_margin":
            router_checkpoint, margin_v4 = None, True
            kind = "native_three_margin"
        else:
            router_checkpoint, margin_v4 = a.checkpoint, False
            kind = ROUTERS[a.router][0]
            if not router_checkpoint:
                raise ValueError(f"--checkpoint is required for {a.router}")
        engine.update(worker_cls="vllm_dual.worker.DualWorker",
                      scheduler_cls="vllm_dual.scheduler.DualScheduler",
                      additional_config={"dual_model": {
                          "enabled": True, "large_model": a.large_model,
                          "router_seed": 17, "mode": "lazy",
                          "sync_forward_enabled": True, "queue_large": True,
                          "merge_route_readback": not margin_v4,
                          "margin_v4": margin_v4,
                          "router_kind": kind,
                          "router_checkpoint": router_checkpoint,
                          "router_large_threshold": a.threshold,
                          "small_kv_cache_bytes": a.small_kv_cache_bytes,
                          "large_kv_cache_bytes": a.large_kv_cache_bytes,
                          "trace_path": str(Path(a.output).with_suffix(".trace.jsonl")),
                      }})
    llm = LLM(**engine)
    params = []
    for prompt in prompts:
        budget = a.max_model_len - len(prompt["prompt_token_ids"])
        params.append(SamplingParams(
            temperature=0, top_p=1, top_k=-1,
            repetition_penalty=a.repetition_penalty,
            max_tokens=budget, seed=42, skip_special_tokens=False,
        ))
    if dual:
        from vllm_dual.trace import SUMMARIES
        SUMMARIES.clear()
    torch.cuda.synchronize()
    started = time.time()
    outputs = llm.generate(prompts, params, use_tqdm=True)
    torch.cuda.synchronize()
    elapsed = time.time() - started
    out = []
    for row, result in zip(rows, outputs, strict=True):
        sample = result.outputs[0]
        item = dict(row, output=sample.text, output_token_ids=list(sample.token_ids),
                    finish_reason=sample.finish_reason, request_id=result.request_id)
        if dual:
            trace = SUMMARIES[result.request_id]
            item.update(large_tokens=trace["large_tokens"],
                        large_history_tokens=trace["large_history_tokens"])
        else:
            item.update(large_tokens=len(sample.token_ids) if a.router == "large" else 0,
                        large_history_tokens=0)
        out.append(item)
    path = Path(a.output); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in out) + "\n")
    total = sum(len(x["output_token_ids"]) for x in out)
    large = sum(x["large_tokens"] for x in out)
    summary = dict(router=a.router, threshold=a.threshold, questions=len(out),
                   seconds=elapsed, output_tokens=total,
                   output_tokens_per_second=total / elapsed,
                   large_token_ratio=large / total if total else 0,
                   vllm_dual_v14="5807d0b85c187b17706e5b739c202cd7c553192b")
    Path(str(path) + ".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
