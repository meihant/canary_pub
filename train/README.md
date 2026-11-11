# Stratos router training

This directory contains portable data preparation, feature extraction, streaming
training, and hyperparameter search code. Data, fixed development responses,
feature caches, and experiment results are not distributed. Commands run from
the repository root; all data and model locations are supplied explicitly.

## Environment

Use Python 3.12 and a CUDA-compatible PyTorch 2.13 build. Install dependencies
with `python -m pip install -r train/requirements.txt`. Transformers is pinned to
5.6.2. Extraction uses PyTorch SDPA and does not require the separate Flash
Attention package. A CPU PyTorch build can load the released router, but feature
extraction, normalization, and training require CUDA.

Acquire Qwen3-0.6B and Qwen3-8B under their upstream terms, then pass their local
directories as `--small` and `--large`. `--allow-download` permits Hugging Face
model identifiers instead. Keep model revisions and tokenizer files fixed across
data preparation, feature extraction, and evaluation.

## Data preparation

The public training source is `bespokelabs/Bespoke-Stratos-35k`, revision
`e25709a08e900b2b346eb67387d4c55ef64f16fb`. The configuration contains the two
public Parquet checksums. Download and verify this source locally:

```bash
python train/train.py download --source /path/to/stratos
```

Prepare two local JSONL inputs. Neither input is included in this repository:

- Held-out questions: each row has `problem` or `raw_problem`. Include the test
  and calibration questions against which training contamination is audited.
  Answers and test labels are not read.
- Development candidates: each row has a unique string `id`, a `domain` from
  `math`, `code`, `if`, `qa`, `safety`, and either `problem` or teacher `messages`.
  Optional `raw_problem` controls question identity when `problem` adds formatting.
  Use independent development splits, never test answers. Public sources may
  include MATH training questions, MBPP validation, and separately reserved
  instruction-following, question-answering, and safety development questions.
  The caller is responsible for acquiring them under their upstream terms.

Generate fixed greedy SLM responses with thinking enabled, repetition penalty
1.1, and a 32,768-token context. Rows with teacher `messages` are preserved.

```bash
python train/references.py --input /path/to/dev_candidates.jsonl \
  --output /path/to/dev_references.jsonl --small /path/to/Qwen3-0.6B
python train/train.py prepare --source /path/to/stratos --study /path/to/run \
  --small /path/to/Qwen3-0.6B --large /path/to/Qwen3-8B \
  --development /path/to/dev_references.jsonl --heldout /path/to/heldout.jsonl \
  --shards 128
```

Question identity removes whitespace and applies Unicode case folding before
SHA256 hashing. The overlap audit also matches word 5-gram sets with Jaccard
similarity at least 0.8 when the query has at least ten distinct 5-grams. Any
training question group matching a held-out question is removed in full,
including all answer variants. Development candidates that overlap the source
training questions or held-out questions are excluded. The process requires
remaining development questions in every configured domain.

Multiple answers to a retained training question are preserved. There is no
answer resampling, class balancing, or question deduplication within training.
The question grouping prevents split contamination; it does not collapse answers.
The Stratos formatting adapter replaces its thought delimiters with Qwen think
tags, drops solution delimiter markers, and omits the source formatting-only
system message. It preserves the supplied reasoning and solution content.

The original development records and removal identities are intentionally not
published. These commands reproduce the training procedure with the caller's
audited splits; they do not promise the original selection outcome or bitwise
retraining of the released checkpoint.

## Feature extraction

Run every training shard from 0 through 127 on GPU workers, then extract the
development set once. The commands below show one training shard:

```bash
python train/train.py extract --study /path/to/run --split train --shard 0
python train/train.py extract --study /path/to/run --split validation --shard 0
```

Every assistant-content and assistant EOS prediction position inside the
32,768-token prefix is a training state. User/system text, role headers, and
separator newlines are context only. Longer answers contribute more states.
Development uses a seed-42 uniform sample of at most 512 positions per answer.

Both language models see exactly the same supplied prefix. Labels are raw
next-token argmax disagreement, without a repetition penalty. Each feature is
the small model's final hidden vector, its largest 100 logits in descending
order, and the embedding of its argmax token: 1,024 + 100 + 1,024 dimensions.
Features are stored in FP16. Chunked causal extraction retains KV state and
computes vocabulary logits only at required prediction positions. No new
training responses are generated.

The full feature cache is large. Budget storage from the number of retained
states times 2,148 times two bytes, plus candidate IDs, labels, and file overhead.
Each extraction worker loads both base models. The streaming trainer also needs
host memory for multiple feature buffers and a CUDA GPU for its optimizer.

## Training and search

```bash
python train/train.py normalize --study /path/to/run
python train/train.py train --study /path/to/run --index 0
python train/train.py train --study /path/to/run --index 1
python train/train.py train --study /path/to/run --index 2
python train/train.py select --study /path/to/run
```

Normalization is fitted on training states only. Each feature block is projected
to 256 dimensions, concatenated, and passed through LayerNorm and an MLP with
widths 1,024 and 512, SiLU activations, and one logit output. Arithmetic in the
router and standardization is FP32.

The configuration searches learning rates 3e-5, 1e-4, and 3e-4, saving epochs 1,
3, 5, and 10. Training starts from scratch with seed 42, AdamW weight decay 1e-4,
an optimizer batch of 65,536 states, and a shuffle buffer of 1,048,576 states.
Files are shuffled each epoch and states are shuffled within bounded buffers.
Every state is visited once per epoch. BCE uses the natural class ratio and
gradient norm clipping at 1.0. The trainer selects a fitting microbatch size and
supports resuming at saved epoch boundaries.

Selection maximizes aggregate development Macro-F1 at a 15% state-selection
budget. Thresholds depend only on predicted scores; equal scores are not split.
Macro-F1 averages the agreement and disagreement class F1 values. Ties between
checkpoints prefer fewer optimizer steps. There is no final refit on development
data. New checkpoints and search records are written only under `--study`.

Run `python train/train.py --help` and `python train/references.py --help` for
the interfaces. `python train/verify.py` performs CPU checks of the released
router, normalization, state sampling, and optimizer schedule.
