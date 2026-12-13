# Native-three relative-margin router training

One implementation supports **Qwen3-0.6B → Qwen3-32B** and
**Gemma 3 1B IT → Gemma 3 27B IT**. Both language models stay frozen.
`configs/*.json` selects `slm`, `llm`, and the native conversation family.
Changing a model pair requires fresh features, margins and normalization.
Token IDs must have identical meanings within a pair; cross-tokenizer pairs are
rejected. Gemma uses its native template and official forward/logit softcapping.

The head and bounded-memory optimizer come from `native_three_relative_margin`
and `train_stratos_margin`. Features are the SLM's final hidden state, sorted
100 largest logits and greedy candidate embedding. The soft target is
`1 - exp(teacher_logit[small_argmax] - max(teacher_logits))`, computed in FP32.
All eligible assistant-content and end-of-turn states contribute once per epoch.
Loss is unweighted soft-target BCE; binary disagreement is diagnostic only.
Training-only mean/std normalization, AdamW LR `3e-5`, weight decay `1e-4`,
effective batch `65536`, seed `42` and deployment epoch **5** are preserved.
Development soft-BCE selects a separate diagnostic checkpoint, not deployment.
No official-R2R fine-tuning is added to this recipe.

## Storage and setup

Keep only code, configs and small logs in this checkout. Set `CANARY_WORK` to a
large **work/scratch volume outside the checkout**. Models, source data, encoded
inputs, features, checkpoints, temporary files and all caches belong there.

```bash
export CANARY_WORK=/path/to/work/canary-native-margin
export HF_HOME="$CANARY_WORK/cache/huggingface"
export HF_XET_CACHE="$HF_HOME/xet"
export XDG_CACHE_HOME="$CANARY_WORK/cache"
export TMPDIR="$CANARY_WORK/tmp"
mkdir -p "$HF_HOME" "$TMPDIR"
python -m pip install -r train/requirements.txt
```

Use Python 3.12 and a CUDA-enabled PyTorch installation. Gemma downloads require
an authenticated Hugging Face account with access granted by Google; use
`hf auth login`, never put tokens in configs. Record the environment/container
identity with the run. CPU tests are not GPU qualification:

```bash
PYTHONPATH=train/code python -P -m unittest discover -s train/tests -v
```

## Download and preprocess

```bash
export PAIR=qwen3_06b_32b  # or gemma3_1b_27b
export RUN="$CANARY_WORK/$PAIR"
python train/preprocessing.py download --config "train/configs/$PAIR.json" \
  --work "$RUN" --source-root "$CANARY_WORK/sources"
```

The three dataset revisions are pinned in `configs/sources.json`: Bespoke
Stratos, NVIDIA Open Reasoning Balanced 100k and ODA-Mixture-500k. Model revisions
are resolved once and retained on retries. Downloads resume using the Hub cache;
`downloads.json` records revisions and file SHA-256 values. `model_config.json`
binds this run to its downloaded models. Do not change its paths after encoding.

Provide complete benchmark test questions as JSONL, with `benchmark`, `split`
(always `test`), `heldout_id`, and `question`. Optional `question_variant` retains
multiple representations of the same question. Its inventory JSON must contain
`questions_sha256` and `counts` (counts of question variants per benchmark).
The historical benchmark inventory covered Math500, AIME2025/2026, GSM8K,
IFEval, HumanEvalPlus, LiveCodeBench v6, MMLU-Pro, BBH, ZebraLogic, GPQA and
HarmBench. Do not substitute sampled evaluation subsets for full test pools.

```bash
python train/preprocessing.py build --work "$RUN" \
  --heldout "$CANARY_WORK/heldout/questions.jsonl" \
  --heldout-manifest "$CANARY_WORK/heldout/inventory.json"
python train/preprocessing.py encode --work "$RUN" --study "$RUN/study" \
  --development "$CANARY_WORK/development.jsonl"
```

`build` validates native reasoning delimiters and normalizes them without
rewriting reasoning. It applies full native-tokenized length 128–32768, exact
question deduplication (Stratos → NVIDIA → ODA priority), then nonempty word-5gram
Jaccard ≥ 0.8 against test questions, on retained representatives only. Gemma
lengths are recomputed with Gemma's tokenizer. Original Qwen population counts
are not asserted for a different tokenizer. Removed records are audited.

The supplied configs require **200** development records: 20 each for Math500,
AIME2026, GSM8K, LiveCodeBench v6, HumanEvalPlus, GPQA-Diamond, MMLU-Pro,
BBH, ZebraLogic and IFEval. HarmBench is excluded. AIME2025 is not a test task;
20 of its questions supply AIME2026 development. MMLU-Pro uses 20 official
validation questions. Other tasks retain their existing calibration sources:
MATH train, MBPP validation for both code tasks, BBH demonstration questions,
and the existing calibration splits for the remaining tasks.
`configs/development.json` fixes source routing, seed 42 and counts.

Build normalized candidate JSONL with `benchmark`, `id`, `question`,
`source_dataset`, and `source_split` matching that policy. Preserve source
revisions and any answer/verifier fields. The selector sorts stable ID hashes,
rejects duplicate IDs/questions within each pool, and writes selected questions,
remaining tests and a hash manifest. Both model pairs use this same selection:

```bash
python train/preprocessing.py development --work "$CANARY_WORK/balanced20" \
  --candidates "$CANARY_WORK/calibration_candidates.jsonl" \
  --heldout "$CANARY_WORK/heldout/questions.jsonl"
```

The resulting `development_questions.jsonl` is a question selection, not yet
training-ready assistant responses. Supply development JSONL with `benchmark`,
`id`, `group_id`, `domain`, and complete `messages` to `encode`. Domains are
`math`, `code`, `if`, `qa`. Shared MBPP questions count as separate benchmark
entries, so 200 records need not mean 200 unique questions. Retained test files
exclude selected question identities and normalized exact question matches;
all variants of a selected question are removed. Development/calibration
training overlaps remain reported under the original native recipe. Test labels
must never choose a checkpoint. Historical 179-record runs remain unchanged.

## Extract and train

A two-GPU worker places the SLM on `cuda:0` and the teacher on `cuda:1`; one GPU
per model must have enough memory for its BF16 weights and the full context KV
cache. Device placement is configurable. Schedule each of the 512 extraction
shards once, limiting concurrency to your allocation. Every worker calls this
same public entrypoint:

```bash
python train/train.py extract --study "$RUN/study" --split train --shard 0 \
  --slm-device cuda:0 --llm-device cuda:1
# Repeat for shards 1..511, then validation:
python train/train.py extract --study "$RUN/study" --split validation
python train/train.py normalize --study "$RUN/study"
python train/train.py train --study "$RUN/study" --index 0
python train/train.py select --study "$RUN/study"
```

Before full work, run actual two-device extraction and head
forward/backward/save/resume using the downloaded models:

```bash
python train/smoke.py --config "$RUN/model_config.json" --work "$RUN/smoke"
```

This requires two CUDA GPUs, compares resumed and uninterrupted model tensors
exactly, and writes `smoke/passed.json` only on success. It uses short synthetic
conversations; also check representative long records before full extraction.
Stop on any failure.
Unit tests and successful downloads do not satisfy that runtime gate.
Completed extraction records are verified on retry. Head training resumes at
saved epoch boundaries using the same shuffle stream. Checkpoints at epochs
1/3/5 include optimizer recovery; interruptions between these boundaries replay
from the latest saved boundary. Nonfinite losses or gradients fail closed.

`plan.json` records Git commit, code/input hashes, model artifact pins and the
full configuration. Preserve it with `downloads.json`, corpus manifests, logs
and the environment version. `artifacts/d_head.pt` is the fixed epoch-5 router;
`artifacts/dev_best_head.pt` is the development diagnostic optimum.

Previous Stratos binary-label code is preserved in
[`archive/stratos_binary`](../archive/stratos_binary/).
