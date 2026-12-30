# Inference

Run the [Canary examples](README.md#canary-router) from the repository root.
The default [Qwen3-0.6B → 8B checkpoint](checkpoints/native_margin_three_0.6_8B.pt) and [adapter](tools/vllm_duo/) are bundled.
Use [baseline/inference.py](baseline/inference.py) for Canary, pure models, other routers and speculative decoding. See the
[router guide](https://github.com/meihant/vllm-duo/blob/v1.4/docs/supported_routers.md)
for other model pairs and checkpoint requirements.

The [sweep entry point](SWEEP.md) defaults to 32,768 tokens including the prompt,
thinking and final answer. The original Canary entry point defaults to 8,192.
To set either explicitly, pass
`--context-window 32768 --max-num-batched-tokens 32768`. The batch budget
must cover the context window. Use the same window for `--grade-only`.

Use the [container installer](install_container.sh) to pin both `vllm` and `vllm_dual` to the same vLLM-Duo v1.4 checkout.
The tested revision is [c7ed93e](https://github.com/meihant/vllm-duo/commit/c7ed93e1acac18f400b466ec46fd8c568c1b3830).
Both entry points default to 16 concurrent requests. For BF16 inference
they read the local safetensors headers of both models and set the total KV
budget to 90% of visible GPU memory minus both weights, rounded down to
whole GiB. At 32K context on an 80 GiB GPU, the Qwen3 0.6B → 32B pair
uses at least 12 GiB for both KV pools and their reserved blocks. The Gemma3
1B → 27B pair needs at least 18 GiB with its hybrid layout. Tied input and output weights count once. The pure model runs
use the same pair budget. For example, the 0.6B and 8B pair receives 69 GiB
on a device with 97,871 MiB visible memory.

For pure LLM, EAGLE-3 and Suffix, the CLI sets
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` before loading PyTorch.
On the tested GH200 image (PyTorch 2.9.0+cu129), setting only
`PYTORCH_ALLOC_CONF` left expandable segments disabled. The CUDA-specific
variable enabled them during 32K startup. Explicit allocator settings
take precedence, with the CUDA-specific variable first. The container
launcher forwards both variables. This does not reduce the KV budget.

The container selects FlashAttention for these dense BF16 models and sets
`VLLM_ENABLE_FLASHINFER_AUTOTUNE=0`. This skips the optional FlashInfer
profiling pass at the maximum token budget after KV allocation. CUDA graph
capture and the benchmark warmup still run. Set
`VLLM_ENABLE_FLASHINFER_AUTOTUNE=1` before invoking `sweep.sh` to opt back in.

Use `--kv-cache-memory-bytes` for a fixed total or other checkpoint formats.
The engine [splits the total between runners](https://github.com/meihant/vllm-duo/blob/v1.4/docs/benchmarking/queued-decoding.md#kv-memory)
using the loaded KV layouts. Activations, CUDA Graphs and runtime buffers also
consume memory. The budget does not guarantee a fixed amount of free memory.

[download.sh](download.sh) rebuilds only the four evaluation tasks in the README.
It checks the eight split files against the [frozen release manifest](train/configs/balanced20_v1.json)
and verifies the 164 HumanEval+ grading files. The other tasks and combined files
used for training require the full benchmark release.

| Dataset flag | Validation source (20 questions each) | Test questions |
|---|---|---:|
| `gsm8k` | GSM8K train | 1,319 |
| `bbh` | BBH demonstrations | 6,511 |
| `humanevalplus` | MBPP validation | 164 |
| `gpqa` | GPQA Main excluding Diamond | 198 |

Each run warms up on 16 validation questions. Use `--smoke` to stop after warm-up
or `--limit 4` to grade four test questions. Use a separate output path per run.

HumanEval+ requires bubblewrap and Linux user namespaces. [run.sh](run.sh) makes
the host's bubblewrap available inside Apptainer. Code grading runs in an isolated
worker. The default grading environment is the active virtual environment.
Use `--grading-env` to override it and `--gold-dir` to override the local tests
directory. See [grading dependencies](tools/grading/requirements.txt) for additional
tasks. IFEval needs NLTK's English `punkt_tab` data.

For graph limits, batching and queue settings, see the
[vLLM-Duo v1.4 tuning guide](https://github.com/meihant/vllm-duo/blob/v1.4/docs/benchmarking/queued-decoding.md).

## Per-run measurements

Every non-smoke run writes `<output>.summary.json` and a one-row
`<output>.summary.csv`. The JSON retains engine options and optional batch
statistics. The CSV contains scalar fields for comparison. Generation results
are saved before grading. Only rows with `grading_complete=true` have final
quality scores. Keep missing measurements empty when combining results.

- **Throughput.** The timer starts after validation warm-up and device
  synchronization. It includes prompt processing, generation and draining
  the last requests. It ends after device synchronization, before writing
  predictions and grading. Use `output_tokens_per_second` for generated
  tokens/s and `questions_per_second` for completed requests/s. Total tokens/s
  counts prompt and generated tokens. Lengths are in tokens, including thinking.
- **Latency.** Request statistics are enabled for vLLM V1. Mean and P95 TTFT
  include queueing. TPOT is the elapsed time between first and last token
  divided by the number of tokens after the first, averaged per request.
  One-token outputs do not contribute to TPOT. The two request counts
  indicate coverage. Missing timestamps give an empty latency. P95 uses
  nearest rank. Use the same engine statistics settings on both sides.
- **GPU memory.** `gpu_memory_peak_gib` is the highest observed NVML memory
  for this process on its CUDA device, sampled every 100 ms and at the
  generation boundaries. It includes resident weights, KV cache and runtime
  allocations. A sample can miss short spikes. NVML requires the optional
  Python bindings provided by nvidia-ml-py. If unavailable, check `nvml_error`
  and `nvml_samples`. The exact PyTorch allocator high-water marks are
  `torch_peak_allocated_gib` for live tensors and `torch_peak_reserved_gib`
  for the caching allocator. They are reported separately. All three refer
  to the synchronized generation window after warm-up on a single GPU.
- **Quality.** Use `metric` and `score` for the task's native metric.
  Accuracy tasks include counts of correct and unknown answers, unknown
  rate and correct answers/s. IFEval keeps strict instruction and prompt
  accuracy. Length-limit counts, truncation rate and large-model token
  fraction are reported for every task.

The sweep and fixed comparison divide output tokens/s by the matching pure LLM
tokens/s. For a wall-time comparison, divide pure LLM seconds by method seconds.
These ratios can differ when methods generate different answer lengths.
Match input and prompt hashes, task, GPU, generation settings, concurrency
and memory budget before comparing.

## Validation deciles

Both inference entry points support optional score calibration. Use the same
model paths, router options and runtime for both commands. For example, with
Bash array `args` containing the usual model, benchmark and scheduler flags:

```bash
python inference.py "${args[@]}" --calibrate-deciles --threshold 0.2 --output canary.json
python inference.py "${args[@]}" --deciles canary.json --threshold 0.8 --output p80.jsonl
```

Calibration reads the 200 frozen validation prompts across ten tasks, without test
inputs or grades. The first threshold controls the reference rollout. Warmup is
excluded. Each free decision has equal weight. The JSON contains linear P10–P90
quantiles and a digest of the saved score array. With `--deciles`, the second
threshold selects a percentile. An ordinary token goes to the large model when
its score strictly exceeds the cutoff. Repeated values can yield identical cutoffs.
Without these flags the original threshold semantics are unchanged.

Scores use the Canary and R2R logits, negative CITER confidence logit
and Co-LLM defer logit.
Random uses the exact uniform quantiles with its original first-token rule.
The realized large-token share and speed depend on the generated trajectory.
