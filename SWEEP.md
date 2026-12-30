# Fox inference

Use Bash, Git, Python 3.11 with venv, Apptainer and one A100 80 GB per task.
HumanEval+ grading requires bubblewrap and user namespaces. Run from the
repository root and keep work on shared storage.

## Prepare

```bash
export CANARY_WORK=/cluster/work/projects/ec403/canary-inference
export CANARY_ARCH=amd64
export SWEEP_PAIRS="qwen8 qwen32 gemma27"
bash download.sh
bash install_container.sh
bash sweep.sh check
```

For the fixed comparison alone set `export SWEEP_PAIRS=qwen32` before setup.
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

All pairs include pure SLM and LLM. Co-LLM uses its trained small model.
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

```bash
bash sweep.sh plan
bash sweep.sh run
bash sweep.sh report
```

Set `MAX_NUM_SEQS` for the entire sweep or pass `--max-num-seqs N` after
any action. The command-line setting takes precedence.

```bash
export MAX_NUM_SEQS=32
bash sweep.sh plan
bash sweep.sh run
bash sweep.sh report
```

The default B16 keeps the original output directory. Other sizes use a
subdirectory such as `b32/` inside the same root, including when using
`SWEEP_DIR`. Each size tunes its own draft lengths and uses its own LLM
baseline. Both CSVs include `max_num_seqs`. This is a concurrency cap. Memory
and available requests can reduce the actual batch size. The fixed
comparison defaults to 16 and takes an explicit `--max-num-seqs`.

Both sweep modes call `baseline/inference.py` with 32,768 context and batch
tokens, and graph cap 1,024. Queued routers use 256 positions, four wait
rounds, incremental penalties, incremental blocks, packed history reuse,
compact steps and overlapped sampling. Gemma's hybrid attention uses the
runtime's full block-table refresh where incremental updates are unsupported.

The full grid schedules 212 tasks with up to 20 concurrent GPUs. Each runs
three tests per setting on GSM8K, BBH, HumanEval+ or GPQA Diamond. Raw router
thresholds are 0.05, 0.2, 0.4, 0.6, 0.8 and 0.95. Each speculative task first
times EAGLE-3 lengths 1–5 or Suffix lengths 4, 8, 16 and 24 on separate prompts.
The highest validation tokens/s wins, with ties going to shorter drafts.
[baseline/validation.py](baseline/validation.py) prepares the timing sets. They exclude warmup and test prompts and contain 200, 49, 70
and 200 questions respectively in the task order above.

The grid saves each expanded command beside the output as `*.command.sh`.
Rerun `run` after unfinished jobs exit. The report writes `summary.csv` and
`validation.csv` under `$CANARY_WORK/outputs/sweep_32k_shared`. Use a fresh
`SWEEP_DIR` when changing models, checkpoints or runtime.
