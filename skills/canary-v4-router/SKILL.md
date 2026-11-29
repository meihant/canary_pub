---
name: canary-v4-router
description: Adapt and evaluate the five Canary token-router checkpoints on vLLM dual-model V4, including raw-candidate R2R, threshold sweeps, and forced-SLM/LLM overhead comparisons.
---

# Canary routers on V4

Use the bundled patch with Qwen3-0.6B + Qwen3-8B. This is the evaluated
**V4 scheduler plus trained-checkpoint adapter**, not upstream V4's default
probability-margin heuristic. Do not substitute that heuristic for Native-Margin.

## Checkpoints and thresholds

Resolve the four Canary names through `checkpoints/routers.json`; verify SHA256
before loading. These are the completed V3/V4 comparison grids, not calibrated budgets.

| Display name | Registry name | Direct score thresholds |
|---|---|---|
| Native-Margin | `native_three_margin` | .1, .2, .4, .6, .8 |
| Native-Standardized | `native_three_standardized` | .2, .4, .6, .8 |
| Margin-R2R300 | `native_three_margin_r2r300` | .1, .2, .4, .6, .8 |
| LiteCoT | `native_litecot_margin` | .1, .2, .4, .6, .8 |
| Official R2R | External official checkpoint | .2, .4, .6, .8, .85, .9, .95 |

Official R2R is **not** a Canary registry entry. Download the Qwen3-0.6B+Qwen3-8B
checkpoint from `nics-efc/R2R_router_collections`; the evaluated file SHA256 is
`6af4449568f46693954bde71d591dafe2d6a2f48e16fd825799a2655bc48aa09`.
Use `r2r/models/router.py` from `thu-nics/R2R` commit
`3ea01d0c47a74eb6fec1c736784f060193c75583` as `official_router_source`.
Comb-Jellies GRPO/span routing is a different adapter and is outside this skill.

## Install the adapter

Set absolute `CANARY_REPO`, `VLLM_DUAL`, and `CANARY_WORK` paths. Keep environments,
base models, checkpoint downloads, caches, temporary files and generated outputs
under `CANARY_WORK`; keep source and small logs in the code directory.
Use a separate vLLM environment, not the HF evaluation environment.
Tested stack: Python 3.12, PyTorch 2.9.0+cu128, vLLM 0.11.2, GH200.

```bash
git clone https://github.com/sw1666666/vllm-dual-model.git "$VLLM_DUAL"
git -C "$VLLM_DUAL" checkout 5807d0b85c187b17706e5b739c202cd7c553192b
skill="$CANARY_REPO/skills/canary-v4-router"
git -C "$VLLM_DUAL" apply --check "$skill/assets/v4-checkpoint-adapter.patch"
git -C "$VLLM_DUAL" apply "$skill/assets/v4-checkpoint-adapter.patch"
export PYTHONPATH="$VLLM_DUAL:$CANARY_REPO/train/code${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export CANARY_TRACE_MODE=summary
export HF_HOME="$CANARY_WORK/cache/hf" XDG_CACHE_HOME="$CANARY_WORK/cache/xdg"
export TMPDIR="$CANARY_WORK/tmp" VLLM_CACHE_ROOT="$CANARY_WORK/cache/vllm"
export TRITON_CACHE_DIR="$CANARY_WORK/cache/triton" TORCHINDUCTOR_CACHE_DIR="$CANARY_WORK/cache/inductor"
export PIP_CACHE_DIR="$CANARY_WORK/cache/pip" TORCH_HOME="$CANARY_WORK/cache/torch"
export CUDA_CACHE_PATH="$CANARY_WORK/cache/cuda"
mkdir -p "$TMPDIR" "$HF_HOME" "$VLLM_CACHE_ROOT"
```

Install/build dependencies for that checkout and hardware. Verify that `vllm` and
`vllm_dual` import from the patched checkout with compatible compiled kernels;
a wheel alone does not activate this adapter. The patch also contains the tested
RMSNorm contiguous-input compatibility fix. Check patched hashes against
`assets/provenance.json`. Apply once to a clean pinned checkout; do not edit an
installation used by running jobs. Packaging was checked by clean patch application
and hashes; its runtime derives from the completed 26-case sweep.

## Run configuration

In the code below, `small`, `large`, `checkpoint`, and `r2r_source` are absolute
local paths; `name` is the selected registry name or `official_r2r`; `delta` is
one direct score threshold. Four Canary variants all use the same loader kind.

```python
from vllm import LLM, SamplingParams
from vllm_dual.config import DualModelConfig

cfg = DualModelConfig(
    enabled=True, large_model=large, mode="lazy", sync_forward_enabled=True,
    queue_large=True, merge_route_readback=True, margin_v4=True,
    router_kind="official_r2r" if name == "official_r2r" else "native_three_standardized",
    router_checkpoint=checkpoint, official_router_source=r2r_source,
    router_large_threshold=delta,
    small_kv_cache_bytes=26306674688, large_kv_cache_bytes=33822867456,
    trace_path=None,
)
llm = LLM(
    model=small, dtype="bfloat16", seed=42, tensor_parallel_size=1,
    max_model_len=8192, max_num_seqs=512, max_num_batched_tokens=32768,
    block_size=16, kv_cache_memory_bytes=56 << 30,
    enable_chunked_prefill=False, enable_prefix_caching=False, async_scheduling=False,
    generation_config="vllm", distributed_executor_backend="uni", enforce_eager=False,
    worker_cls="vllm_dual.worker.DualWorker",
    scheduler_cls="vllm_dual.scheduler.DualScheduler",
    additional_config={"dual_model": cfg.to_dict()},
)
# For each fully templated prompt: budget = 8192 - len(prompt_token_ids).
# SamplingParams(temperature=0, top_p=1, top_k=-1, seed=42,
#                repetition_penalty=1.15, max_tokens=budget, skip_special_tokens=False)
```

Use thinking-enabled Qwen chat templates. For GSM8K, append exactly
`\nPlease put your final numerical answer on a separate line in the format: #### <answer>.`
to the question. Evaluate all 1,319 test questions with the grader at
`hf_eval/code/normalization/scripts/screen_gsm8k.py`. Warm up with 32 training
questions, at most 64 new tokens; exclude warmup/load/compile/tokenization/grading
from timing. Time the synchronized complete `generate` call, including prefill,
routing and KV catch-up. Use native continuous batching, not HF fixed-slot emulation.
The 56 GiB total is split **24.5 GiB SLM / 31.5 GiB LLM**; explicit KV bytes override
`gpu_memory_utilization`. Change all three byte settings together if memory requires it.

## Preserve these semantics

- Router candidate = **raw SLM logits argmax**, before repetition penalty, for all
  five routers. Native features are hidden + sorted top-100 raw logits + candidate
  embedding, concatenated then FP16-rounded; checkpoint mean/std is applied internally.
  R2R uses its original FP32 classifier with the raw candidate. Do not normalize twice.
- Select LLM when `score >= delta`. Runtime actions are **0=SLM, 1=LLM**; do not copy
  the opposite action numbering from HF contract metadata. Thresholds are not token quotas.
- Apply repetition penalty **once per token ID to generated history only** during final
  sampling. The patch excludes prompt tokens and gives the private LLM sampler the
  shared generated history, including SLM tokens. Do not penalize router input logits.
- Before full runs, audit 4 training questions x 64 tokens (`CANARY_TRACE_MODE=audit`,
  eager, batch 4): selected token equals the penalized selected-model argmax; route
  matches threshold. Exercise B512 KV preemption with 512 training requests x 768
  tokens and `CANARY_SPARSE_AUDIT=1`; require actual preemption and successful audits.
  Formal timing uses summary mode, sparse audit off. V4 `decide_device` emits token
  audits but does **not** populate legacy `features.pt`; do not require that file.
- Reuse results only when model/checkpoint hashes, inputs, prompt, decoding, runtime,
  KV split and timing protocol match. Preserve historical outputs. Report accuracy,
  generation seconds, output tokens/s, token-weighted 8B share and Jaccard repetition:
  adjacent non-overlapping full 128-token blocks, sets of token 5-grams, Jaccard >= .8;
  flag any matching pair in generated thinking + answer, excluding the prompt and
  incomplete final block. Outputs shorter than 256 tokens are unflagged.

## Forced routing and timing

Compute router scores normally, then override `decide_device` actions to all zeros
(forced-SLM) or ones (forced-LLM); bypassing SLM/router computation is a different test.
For forced-SLM, assert zero real 8B forwards and exact output parity with standard SLM.
Pair full GSM8K runs on one GPU twice in ABBA order; standard SLM uses 24.5 GiB KV.
Microbenchmarks use fixed B16, prefix2048, decode64, 10 repeats, prefill excluded;
forced-LLM output cycles include both SLM/router and LLM flush. Compare to standard
LLM with the same 31.5 GiB LLM KV. Use clean wall-time medians; collect CUDA probes
separately and never add overlapping CPU/GPU intervals. Do not mix full-run seconds
with microbenchmark milliseconds or equate batch512 with 512 requests per LLM call.
