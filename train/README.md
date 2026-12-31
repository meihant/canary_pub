# Gemma 3 1B → 27B router

Run in Bash with a fresh work directory, pinned model and corpus downloads,
and the frozen balanced20_v1 release. Use the [training snapshot](https://github.com/meihant/canary_pub/tree/c1d8f330/train)
and [publication tools](https://github.com/meihant/canary_pub/tree/ed15dc2e/tools/slurm).
Set `ROOT` to the absolute run directory. Its `runtime.json` sets `early_slm` to true
and points to the training snapshot and benchmark root. The pair directory
contains the resolved `model_config.json` and `downloads.json`.

```bash
set -euo pipefail
pair=gemma3_1b_27b
BENCH=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["benchmark_root"])' "$ROOT/runtime.json")
work="$ROOT/$pair"
study="$work/study"
train="$ROOT/code_c1d8f330/train"
tools="$ROOT/repository/tools/slurm"
export CANARY_CODE_COMMIT=c1d8f3303a361e038988b48e2a3092b4145cd354
stage() { python3 -P -u "$train/cluster.py" "$1" --root "$ROOT" --pair "$pair"; }

# Prepare data and check both models (2 GPUs) and the feature pool (4 GPUs).
stage corpus
python3 -P -u "$train/smoke.py" --config "$work/model_config.json" --work "$work/gpu_smoke"
stage check-slm
stage development
python3 -P -u "$train/preprocessing.py" encode --work "$work" --study "$study" \
  --development "$work/development_responses/development_messages.jsonl"

# Extract 1B features, check the longest shard, then label with 27B.
stage slm
# Use the same GPU environment as development for this cache check.
python3 -P -u "$train/preprocessing.py" development-responses --work "$work" --benchmark-root "$BENCH" --cached-only
stage slm-validation
stage prepare
python3 -P -u "$train/feature_pool.py" --study "$study" --mode teacher --workers 4

# Normalize once. Run the train command in a Slurm array with indices 0–2.
python3 -P -u "$train/train.py" normalize --study "$study"
python3 -P -u "$train/train.py" train --study "$study" --index "$SLURM_ARRAY_TASK_ID"
```

After all three trials finish, use the run's `chain.json` to select the lowest
validation soft BCE across epochs 1, 3 and 5. The publisher pushes the selected
[checkpoint](../checkpoints/native_margin_three_gemma3_1b_27b.pt) to the project repository and verifies its SHA-256.

```bash
python3 -P -u "$tools/original_pool.py" select-best "$ROOT" "$pair" "$ROOT"
python3.11 "$tools/cluster.py" publish --root "$ROOT" --pair "$pair"
```
