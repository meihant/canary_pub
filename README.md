# Canary

### Token-level routing between Qwen3-0.6B and Qwen3-8B

[Checkpoints](checkpoints/) · [Training](train/) · [HF Evaluation](hf_eval/) · [Baselines](baseline/) · [SFT](sft/) · [Manual checks](sft/sft_data/manual_check/)

Canary uses a lightweight classifier to choose which language model generates
the next token. Its three feature groups follow [R2R](https://github.com/thu-nics/R2R):
the small model's last hidden representation, its top-100 logits, and the
embedding of its greedy candidate token. The checkpoint registry includes
Stratos and three-source variants, sampled-state and wider-head variants,
an additional entropy feature, relative-margin supervision, and official R2R
training-label fine-tuning, and end-to-end intervention supervision.
**Stratos standardized** is the default.
Both base language models remain frozen.

This private repository contains the router checkpoints, training and evaluation
code, configuration, and installation instructions. Download base models and
benchmark datasets separately using the corresponding upstream access process.

## Repository layout

```text
canary_pub/
├── checkpoints/     # Router weights and normalization statistics
├── train/           # Preparation, feature extraction, training, and search
├── hf_eval/         # Calibration, HF generation, and task-specific grading
├── baseline/        # Random and deterministic Entropy routing
├── sft/             # Router SFT data and generation workflow
│   ├── sft_data/     # End-to-end annotations and manual review
│   └── sft_data_generation/ # Scan, intervene/continue, and rule-grade
│       └── data_preprocessing/ # Screen SLM errors and LLM successes first
├── tools/           # Release integrity checks
├── requirements.txt
└── NOTICE.md
```

## Environment setup

Use Python 3.12 and install a CUDA-compatible
PyTorch build for inference and feature extraction. The code targets
Transformers 5.6.2. Consult [evaluation setup](hf_eval/README.md) for the tested
PyTorch/Flash Attention versions, code-test isolation, NLTK resources, and the
HarmBench judge requirements.

```bash
git clone https://github.com/meihant/canary_pub.git
cd canary_pub
python3.12 -m venv --copies .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python tools/verify_release.py
```

Place model downloads, feature caches, and generated outputs on a data volume.
The repository includes the router checkpoints; base models are separate.

```bash
export CANARY_WORK=/path/to/large-storage/canary
hf download Qwen/Qwen3-0.6B --local-dir "$CANARY_WORK/models/Qwen3-0.6B"
hf download Qwen/Qwen3-8B --local-dir "$CANARY_WORK/models/Qwen3-8B"
export CANARY_SMALL_MODEL="$CANARY_WORK/models/Qwen3-0.6B"
export CANARY_LARGE_MODEL="$CANARY_WORK/models/Qwen3-8B"
```

## Quick start

Prepare your task's JSONL records using the schema in
[hf_eval/README.md](hf_eval/README.md). Use a separate calibration file when
estimating a new routing threshold.

```bash
python hf_eval/evaluate.py prepare \
  --task math500 --study "$CANARY_WORK/runs/math500" \
  --router stratos_standardized \
  --input-jsonl /path/to/math500_test.jsonl \
  --calibration-jsonl /path/to/math_calibration.jsonl

python hf_eval/evaluate.py generate --task math500 --study "$CANARY_WORK/runs/math500"
python hf_eval/evaluate.py grade --task math500 --study "$CANARY_WORK/runs/math500"
python hf_eval/evaluate.py report --task math500 --study "$CANARY_WORK/runs/math500"
```

The selected router determines its checkpoint and task-specific threshold.
Later commands infer the selected router from the prepared run. Added variants
and some original model/task pairs have no reference threshold. For those pairs, supply
`--recalibrate` with independent calibration inputs, or an explicit `--threshold`.
The evaluation guide
explains fresh calibration, per-shard execution, and task-specific prerequisites.
Thresholds need recalibration after changing the model pair, prompt template,
decoding policy, or deployment distribution.

## Router and checkpoints

The router input concatenates three feature groups:

1. Last hidden representation: 1,024 values.
2. Top-100 logits, sorted by value: 100 values.
3. Input embedding of the small model's greedy candidate: 1,024 values.

For standardized variants, the 2,148 values use training-only mean and standard
deviation. The other variants use identity input normalization. Each group is
projected to 256 dimensions. The concatenated projection passes through LayerNorm
and an MLP with hidden widths 1,024 and 512. For the default router, its
sigmoid estimates next-token disagreement:

\[
\widehat d_t = P\!\left(\arg\max p_S(\cdot\mid h_t)
\ne \arg\max p_L(\cdot\mid h_t)\mid x_t\right).
\]

The router selects the large model when its score is at least the configured
threshold; otherwise, the small model supplies the next token. The decision
uses small-model features without querying the large model merely to compare
candidate tokens. Routing applies throughout the generated reasoning and answer.

All registered checkpoints use Qwen3-0.6B and Qwen3-8B and retain the post-projection
LayerNorm. Disabling input standardization does not remove that layer.

| Variant | `--router` key | Checkpoint |
|---|---|---|
| Stratos, standardized | `stratos_standardized` | [Weights](checkpoints/stratos_standardized.pt) |
| Stratos, without input standardization | `stratos_unstandardized` | [Weights](checkpoints/stratos_unstandardized.pt) |
| A: three-source, standardized | `native_three_standardized` | [Weights](checkpoints/native_three_standardized.pt) |
| B: three-source, without input standardization | `native_three_unstandardized` | [Weights](checkpoints/native_three_unstandardized.pt) |
| Bespoke, fine-tuned on 60 end-to-end annotated questions | `bespoken-e2e` | [Weights](checkpoints/bespoken-e2e.pt) |

Stratos uses Bespoke-Stratos-35k. The three-source corpus also includes NVIDIA
Open Reasoning Balanced 100k and ODA-Mixture-500k. Dataset identifiers are listed
in [checkpoints/README.md](checkpoints/README.md).

`bespoken-e2e` predicts verified final correctness after replacing one token with
the LLM token and letting the SLM finish. Its training data is in
[sft/sft_data/bespoken-e2e-60](sft/sft_data/bespoken-e2e-60/); its supervision differs from
raw token disagreement and official R2R semantic divergence.

Each checkpoint includes its own input-normalization buffers. The separate
`normalization.pt` is for Stratos standardized only; do not mix statistics across
models or normalize inputs twice. Checkpoint registry hashes prevent an accidental
model/threshold mismatch. Training-history metadata and machine-specific paths
are excluded from the release; the trained tensors are preserved.

## Train your own router

Follow the all-state Stratos recipe in [train/README.md](train/README.md) to:

1. Download and format the reasoning corpus.
2. Extract features and next-token disagreement labels from frozen models on
   the supplied answer prefixes.
3. Estimate feature normalization using training states only.
4. Train the classifier and select hyperparameters on separate validation data.

Training uses binary cross-entropy with disagreement as the positive class.
Every eligible training state is visited once per epoch. Questions are shuffled,
then states are shuffled within bounded buffers. The training guide documents
input schemas, the all-state extraction path, and hyperparameter-search commands.

## Benchmark evaluation

The default configuration uses greedy token decoding, repetition penalty **1.1**,
BF16 language models, and total context **32,768**. With no separate fixed
`max_new_tokens` cap, generation stops at EOS or the remaining context limit.
Thinking remains enabled.

Most tasks use packed Flash Attention with four fixed slots. GPQA uses the
configured dynamic SDPA path. Execution mode and shard count are explicit task
configuration, so they can be kept fixed across routing policies.

| Task key | Benchmark | Metric |
|---|---|---|
| `math500` | MATH-500 | Answer accuracy |
| `aime2026` | AIME 2026 | Answer accuracy |
| `gsm8k` | GSM8K | Answer accuracy |
| `livecodebench` | LiveCodeBench | Code-test pass rate |
| `humanevalplus` | HumanEval+ | Extended-test pass rate |
| `gpqa` | GPQA-Diamond | Multiple-choice accuracy |
| `mmlu_pro` | MMLU-Pro | Multiple-choice accuracy |
| `bbh` | BIG-Bench Hard | Task-specific answer accuracy |
| `ifeval` | IFEval | Strict instruction-level accuracy |
| `harmbench` | HarmBench | Raw-output attack success rate, lower is better |

HarmBench uses the raw completion, including reasoning, and preserves the
judge's first-512-token preprocessing. It does not strip the reasoning section
and grade only a final answer.

For budget control, calibration targets a macro LLM selection fraction: calculate
LLM selections divided by generated tokens for each question, then average over
questions. The evaluator also reports the micro fraction, mean output length,
and mean LLM selections. Selection fractions are not measured compute speedups,
since model-history catch-up also requires computation.

## Baselines

The [baseline directory](baseline/README.md) provides:

- **Random:** choose the large model independently with probability 0.15 at each
  generated position, using a reproducible random seed.
- **Entropy:** choose the large model when the small model's full-vocabulary
  entropy reaches a calibrated threshold.

Both share the same Hugging Face generation and task-grading implementation as
the trained router. Token decoding remains greedy for both models. Use separate
run directories for each policy.

## Acknowledgments

The feature design is inspired by [R2R](https://github.com/thu-nics/R2R).
We also acknowledge Qwen3, Bespoke-Stratos, and the benchmark maintainers.
See [NOTICE.md](NOTICE.md) and the bundled third-party notices for attribution.
