# Fox inference

Use Bash, Git, Python 3.11 with venv, Apptainer and one A100 80 GB per task.
HumanEval+ grading requires bubblewrap and user namespaces. Run from the
repository root and keep work on shared storage.

## Prepare

```bash
export CANARY_WORK=/cluster/work/projects/ec403/canary-inference
export CANARY_ARCH=amd64
export SWEEP_PAIRS=qwen32
bash download.sh
bash install_container.sh
bash sweep.sh check
```

To prepare all pairs, set `export SWEEP_PAIRS="qwen8 qwen32 gemma27"` before setup.
Gemma requires model access and an authenticated Hugging Face download host
(`HF_TOKEN`). A missing final Canary checkpoint stops the check. Rerun
`download.sh` after publication. Keep existing snapshots as symlinks under
`$CANARY_WORK/models` if they match the pinned checksums. Make their targets
visible inside Apptainer.

For different login and GPU architectures, set `CANARY_ARCH` to the GPU host
architecture (`amd64` or `arm64`). Run `bash install_container.sh --prepare-only`
on the connected login host, then `bash install_container.sh` once on the
target host. It builds Suffix from the cached source and uses the pinned
vLLM-Duo checkout directly.

| Pair | Directories under `models/` | Canary file under `checkpoints/` | Other methods |
|---|---|---|---|
| qwen8 | Qwen3-0.6B, Qwen3-8B | native_margin_three_0.6_8B.pt | R2R, Suffix, EAGLE-3 |
| qwen32 | Qwen3-0.6B, Qwen3-32B | native_margin_three_0.6_32B.pt | R2R, CITER, Co-LLM, Suffix, EAGLE-3 |
| gemma27 | gemma-3-1b-it, gemma-3-27b-it | native_margin_three_gemma3_1b_27b.pt | Suffix |

The qwen8 and gemma27 grids also run pure SLM and LLM. Co-LLM uses its trained small model.
R2R uses separate heads for 8B and 32B. EAGLE-3 uses the matching
`Qwen3-8B-speculator.eagle3` or `Qwen3-32B-speculator.eagle3` directory.

## Fixed Qwen3 0.6B → 32B comparison

Set `CANARY_WORK` as above. Each batch size runs all 1,319 GSM8K test prompts
once per method with natural stopping. Use a fresh work directory for a new
comparison or a separate `GSM8K_OUTPUT` per batch size.

```bash
for b in 16 32 64; do
    bash sweep.sh fixed plan --max-num-seqs "$b"
    bash sweep.sh fixed check --max-num-seqs "$b"
    bash sweep.sh fixed submit --max-num-seqs "$b"
done
```

Each submission requests eight single-GPU tasks. The defaults target Fox.
On Olivia set `SWEEP_ACCOUNT=nn9851k`, `SWEEP_GPUS=1`, `SWEEP_MEM=128G`
and `SWEEP_TIME=04:00:00` in the exported environment. Use a Python 3.11+
interpreter for planning and reporting (`SWEEP_PYTHON` overrides discovery).
On an allocated GPU, run one method or a warmup check directly.

```bash
bash sweep.sh fixed smoke llm --max-num-seqs 32
bash sweep.sh fixed run canary --max-num-seqs 64
```

| Method | Fixed setting |
|---|---|
| llm, slm | Incremental repetition penalty |
| canary | 0.45 |
| citer | 0.915 |
| collm | 0.55 |
| r2r | 0.83 |
| eagle3 | 3 draft tokens with the Qwen3-32B speculator |
| suffix | Up to 24 draft tokens |

The fixed comparison skips draft selection. Both speculative methods use
draft-aware penalties and must verify drafts during generation. Their reports
leave routing and LLM forward counters blank. After the arrays finish, run

```bash
for b in 16 32 64; do
    bash sweep.sh fixed report --max-num-seqs "$b"
done
```

Each `$CANARY_WORK/outputs/gsm8k_b${b}_32b/` directory contains
`comparison.csv`, per-method summaries and the exact submission and run
commands. Each `METHOD.run.sh` records the sweep command and expanded Python
arguments. Replay it from the repository root. A completed, verified output
is reused. A smoke run only warms the engine and writes a separate command log.

LLM calls count measured forward passes after warmup. Positions include prefill,
catch-up and decode, excluding graph padding. Divide total positions by calls
for positions per forward. The LLM ratio counts generated tokens selected from
the LLM. Speedup uses the measured pure 32B output tokens/s. Q90 means at
least 90% of the pure 32B correct count.

The report includes mean, median, P95, P99 and valid request counts for
latencies in milliseconds. Each `*.latencies.csv` keeps the underlying rows.

| Metric | Per-request definition |
|---|---|
| TTFT | Arrival to first token, including queue time |
| TPOT | First to last token divided by output length minus one, for multi-token answers |
| E2E | TTFT plus elapsed time from first to last token |
| TTPT | E2E divided by output length, including queue and prefill |
| Queue | Enqueue to first scheduling |
| Prefill | First scheduling to first token, also reported per input token |
| Decode | First to last token |

All 1,319 questions enter one offline batch. Later requests can wait behind many
others. TTFT and TTPT reflect that wait. `aggregate_ms_per_output_token` uses
wall time divided by total output tokens across the batch. Peak memory includes
NVML process samples and PyTorch allocation and reservation peaks in GiB.

## Four-task sweep

The default grid runs Qwen3 0.6B → 32B at B32 once per setting on the
full GSM8K, BBH, HumanEval+ and GPQA Diamond test sets. Each dataset gets
36 router tests and two speculative tests. A fresh run submits 152 single-GPU
tasks with a concurrency limit of 10.

| Methods | Settings |
|---|---|
| Canary, CITER, Co-LLM, R2R | Raw thresholds 0.1 through 0.9 in steps of 0.1 |
| EAGLE-3 | 3 draft tokens |
| Suffix | Up to 24 draft tokens |

```bash
bash sweep.sh check
bash sweep.sh plan
bash sweep.sh run
bash sweep.sh report
```

The grid stores `summary.csv` under
`$CANARY_WORK/outputs/sweep_32k_shared/b32/`. The Tokens/s column uses all
generated test tokens divided by measured generation time, including the
final requests. Warmup and grading are excluded. Speedup is NA without a
matching pure LLM run. The grid saves each expanded command beside its
output as `*.command.sh`. After jobs exit, rerun `run` to submit missing
settings. Use a fresh `SWEEP_DIR` when changing models, checkpoints or runtime.

Set `MAX_NUM_SEQS` or pass `--max-num-seqs N` after any action. The flag takes
precedence. B16 keeps the original output root. Other sizes use `bN/`
subdirectories. The separate `fixed` command still defaults to B16.
Set `SWEEP_ACCOUNT`, `SWEEP_GPUS` and `SWEEP_MEM` for other clusters.
`SWEEP_TIME` overrides both the BBH and other task time limits.

Both modes use a 32,768-token context and batch budget with graph cap 1,024.
Queued routers use 256 positions, four wait rounds, incremental penalties,
incremental blocks, packed history reuse, compact steps and overlapped sampling.
Gemma uses full block-table refresh where incremental updates are unsupported.

Each speculative method skips validation when its draft length list has one
entry. To tune a method, put multiple lengths in its `eagle_tokens` or
`suffix_tokens` array in `sweep.sh`. The highest validation throughput wins,
with ties going to shorter drafts. Only tuned methods have rows in
`validation.csv`. The timing prompts exclude warmup and test questions.
