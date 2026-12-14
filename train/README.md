# Native Margin Three

This directory trains the three-feature relative-margin router with one shared
implementation. It supports Qwen3-0.6B → Qwen3-8B, Qwen3-0.6B → Qwen3-32B
and Gemma 3 1B IT → Gemma 3 27B IT. Both language models stay frozen.
Shared data and feature utilities live in [tools/canary](../tools/canary/).
The [cluster tools](../tools/slurm/) run checks and schedule jobs.
See [the archive](../archive/README.md) for earlier training recipes.

`configs/*.json` selects `slm`, `llm`, and the native conversation family.
Changing a model pair requires fresh features, margins and normalization.
Token IDs must have identical meanings within a pair; cross-tokenizer pairs are
rejected. Gemma uses its native template and official forward/logit softcapping.

The [router head](../tools/canary/checkpoint.py) takes the SLM's final hidden state, sorted
100 largest logits and greedy candidate embedding. The soft target is
`1 - exp(teacher_logit[small_argmax] - max(teacher_logits))`, computed in FP32.
All eligible assistant-content and end-of-turn states contribute once per epoch.
Loss is unweighted soft-target BCE; binary disagreement is diagnostic only.
Training-only mean/std normalization, AdamW weight decay `1e-4`, effective
batch `65536` and seed `42` are preserved. All three pairs search learning rates
`1e-5, 3e-5, 1e-4` at epochs `1, 3, 5` (nine candidates). Minimum validation
state-mean soft BCE selects the final learning rate and epoch; ties prefer fewer
steps, then lower learning rate. Final training restarts from seed 42 using only
train, with those selected hyperparameters. Validation is never merged into train
and test never selects hyperparameters. This replaces fixed epoch-5 deployment.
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
PYTHONPATH=. python -P -m unittest discover -s tests/training -v
```

## Download and preprocess

```bash
export PAIR=qwen3_06b_8b  # or qwen3_06b_32b or gemma3_1b_27b
export RUN="$CANARY_WORK/$PAIR"
python train/preprocessing.py download --config "train/configs/$PAIR.json" \
  --work "$RUN" --source-root "$CANARY_WORK/sources"
```

The three dataset revisions are pinned in `configs/sources.json`: Bespoke
Stratos, NVIDIA Open Reasoning Balanced 100k and ODA-Mixture-500k. Model revisions
are resolved once and retained on retries. Downloads resume using the Hub cache;
`downloads.json` records revisions and file SHA-256 values. `model_config.json`
binds this run to its downloaded models. Do not change its paths after encoding.

The default release is `balanced20_v1`: ten benchmarks, 20 validation records
per benchmark. Set `CANARY_BENCHMARK_ROOT` to its frozen `development/` folder.
The repository's `configs/benchmark_default.json` pins its release SHA256.
To restore source data and reproduce the split (historical source snapshots must
match the checksums in `configs/benchmark_sources.json`):

```bash
export BENCH_WORK="$CANARY_WORK/benchmarks/balanced20_v1"
python train/preprocessing.py benchmarks-download --work "$BENCH_WORK" --historical-root /path/to/historical/canary
python train/preprocessing.py benchmarks-assemble --smoke --work "$BENCH_WORK"
python train/preprocessing.py benchmarks-assemble --work "$BENCH_WORK"
python train/preprocessing.py benchmarks-freeze --work "$BENCH_WORK"
export CANARY_BENCHMARK_ROOT="$BENCH_WORK/development"
python train/preprocessing.py build --work "$RUN"
python train/preprocessing.py development-responses --smoke --work "$RUN"
python train/preprocessing.py development-responses --work "$RUN"
python train/preprocessing.py encode --work "$RUN" --study "$RUN/study" \
  --development "$RUN/development_responses/development_messages.jsonl"
```

Frozen `tasks/<benchmark>/{validation,test}.jsonl` contain prompts and verifier
metadata. `development_questions.jsonl` is the shared validation question list;
`test_questions.jsonl` is the complete retained test pool. All artifacts are
hashed in `release.json`; modifying a frozen artifact makes preprocessing fail.
ZebraLogic public data contain answer placeholders. Downloads require authorized
access to the pinned official gold repository; actual solutions are embedded in
the work-volume verifier records and never published in the code repository.
LiveCodeBench gold files reference hash-checked source Parquet rows; hidden tests
are loaded on demand during scoring.

`build` defaults to `--response-format-policy native_or_structural`: native
Stratos/OpenO1/think tags, an implicit start before `</think>`, unlabeled reasoning
before `<answer>`, and exactly one explicit final-answer heading normalize to
`<think>reasoning</think>final`. It preserves content, including final headings;
it never infers a boundary from a boxed expression, concluding sentence or number.
Ambiguous/malformed records remain excluded. Use `--response-format-policy native_only`
to reproduce the earlier strict filter. The manifest records the policy and per-format
counts; every format rejection has a source locator and detailed reason in the audit.
Evaluation already extracts the final segment after `</think>`; generated outputs,
frozen validation responses, decoding and scoring are unchanged by corpus normalization. It applies full native-tokenized length strictly below 32768 (no minimum length) and exact
training-question deduplication (Stratos → NVIDIA → ODA priority).

**Validation AND test decontamination:** before retaining a training record,
compare its user question against both raw questions and formatted prompts of
all frozen validation and test records. Remove a record if either criterion hits:

- Exact equality after NFC/newline normalization, removal of the legacy boxed-answer
  prefix, whitespace collapsing and case folding. This also covers short questions.
- Nonempty Unicode word 5-gram sets have Jaccard similarity ≥ 0.8, using the original
  lossless prefix-index candidate retrieval. Empty gram sets never match this rule.

Matching operates on retained deduplication representatives, never on assistant
answers or benchmark labels. `corpus/audit.jsonl` records each removal's source
record ID, reason, matched benchmark/split/question ID, method and score.
`corpus/manifest.json` binds the frozen release, both question-file hashes and
`development_excluded=true`. There is no semantic/paraphrase guarantee.
Gemma lengths are recomputed with Gemma's tokenizer. Model pairs may consequently
retain different training rows but use the same frozen validation/test questions.

Validation responses use the SLM's native chat template, greedy generation
(`do_sample=False`), `repetition_penalty=1.1`, and a new-token budget of
`context_window - prompt_tokens - 8`. EOS and budget exhaustion are both valid
stops. A budget-limited response is an incomplete prefix, not a completed answer;
no question is dropped or replaced. Each record saves exact prompt/response token
IDs, a token hash, budget, EOS IDs and `stop_reason` (`eos` or `length`). Router
validation extracts from those exact prefixes and samples only actual generated
tokens (up to 512 positions per question); it never inserts a synthetic EOS or
retokenizes the decoded answer. Both models see the same SLM-generated prefix.
This state-level validation does not claim completed benchmark-answer accuracy.
Stop counts are saved in response receipts and `study/data_summary.json`.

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
rejects duplicate IDs and deduplicates normalized questions within each pool, and writes selected questions,
remaining tests and a hash manifest. Both model pairs use this same selection:

```bash
python train/preprocessing.py development --work "$CANARY_WORK/balanced20" \
  --candidates "$CANARY_WORK/calibration_candidates.jsonl" \
  --heldout "$CANARY_WORK/heldout/questions.jsonl"
```

The resulting `development_questions.jsonl` contains selected questions.
`development-responses` turns them into training-ready messages with the configured
frozen SLM, native chat template, greedy decoding, repetition penalty 1.1 and
seed 42. It requires a successful two-question GPU smoke first, saves one bound
response per question for resume, and rejects context truncation. The model pair
therefore shares question membership, not another model's generated responses.
Generation never reads verifier labels. Supply development JSONL with `benchmark`,
`id`, `group_id`, `domain`, and complete `messages` to `encode`. Domains are
`math`, `code`, `if`, `qa`. Shared MBPP questions count as separate benchmark
entries, so 200 records need not mean 200 unique questions. Retained test files
exclude selected question identities and normalized exact question matches;
all variants of a selected question are removed. Validation and test questions are excluded from training by the rules above. Test labels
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
python train/train.py search --study "$RUN/study"
python train/train.py final --study "$RUN/study"
```

Before full work, run actual two-device extraction and head
forward/backward/save/resume using the downloaded models:

```bash
python tools/slurm/smoke.py --config "$RUN/model_config.json" --work "$RUN/smoke"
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
and the environment version. `hyperparameter_search.json` records all nine candidates and selection.
`final_training_complete.json` binds the final fit and
`final_refit/artifacts/d_head.pt`, the router to publish. The artifact names are
`native_margin_three_qwen3_0.6b_8b.pt`, `native_margin_three_qwen3_0.6b_32b.pt` and
`native_margin_three_gemma3_1b_27b.pt`.

The Qwen3-0.6B to Qwen3-8B pair uses `configs/qwen3_06b_8b.json` with the same
entrypoints and search grid. Its deployment filename is
`checkpoints/native_margin_three_qwen3_0.6b_8b.pt`.
Completed download receipts may reference shared immutable source/model directories;
the downloader verifies every recorded file hash before reusing them.

Olivia orchestration is in [tools/slurm](../tools/slurm/). The work-root
`runtime.json` pins `code`, Git `commit`, frozen `benchmark_root`, and a small-log
`logs` directory. Each pair directory contains `requested_config.json` and optional
verified shared `downloads.json` receipts. Invoke `python tools/slurm/cluster.py submit --root ROOT
--pair PAIR`. The preparation allocation gates full work on actual two-GPU
save/resume/search/refit smoke, corpus contamination smoke, generation smoke and
the production shard containing the longest training sequence. Once all three pairs pass their gates, the last preparation job submits all
three pipelines concurrently, each with 512 train shards plus validation (at most four concurrent two-GPU workers
per pair), followed by normalization/search/refit and automatic GitHub publication.
Failed stages block downstream work; retries preserve immutable inputs and feature
files. Check `submitted.json`, `scheduled.json` and `published.json` in each work
folder. A submitted job is not evidence of a passed GPU smoke or completed training.

Environment: [tested versions and minimal Conda setup](../tools/slurm/environment/README.md).


Validation responses are shared by the SLM, independently of the teacher. The
cache key binds actual SLM/model/tokenizer file hashes, family, context budget,
frozen question release, generation policy and torch/transformers versions.
The default cache is `$RUN/../validation_cache`; `--response-cache-root` overrides
it. Generate with `development-responses --smoke`, then without `--smoke`.
The first two smoke responses are reused in the full population, not regenerated.
A second teacher runs `development-responses --cached-only` to verify and link the
same immutable JSONL without loading a generation model. Missing/changed files,
question identities or hashes fail closed. Both Qwen pairs use one cache; Gemma
uses its own cache over exactly the same 200 questions. Optional
`--import-responses-from /work/previous_run` verifies compatible exact-token
responses and records original file hashes and generation provenance.

The scheduler uses one single-GPU `development` producer per family. Both Qwen
prepare jobs depend on the same producer; they retain independent GPU smoke,
corpus, teacher extraction and router training. All active pairs must pass capacity gates before full extraction. Generation reaching the budget is saved once;
there is no retry-until-EOS or repetition-based early stopping.

SLM feature tensors and argmax candidates are also shared on the work volume
(default `$RUN/../slm_feature_cache`, configurable via `slm_feature_cache`). Keys
bind SLM weight hashes, actual input token IDs, exact sampled positions, extraction
chunk/top-k, feature code and runtime versions. A per-record file lock serializes
producers, and checksum/shape/finite checks guard reuse. Pair-local label files
reference this tensor once instead of copying it. Each teacher independently
computes margin and disagreement using the shared SLM candidate; 8B and 32B labels
are never shared. Extraction receipts report SLM cache hits/misses.

Every validation checkpoint retains the overall state-mean soft BCE selection
objective and additionally reports `by_stop_reason` metrics (`eos`, `length`) and
`length_response_fraction`. Response-cache receipts report question counts and
length-limit frequency. Synthetic/manual smoke inputs use a `provided` group.


Shared Qwen production layout (set `active_pairs` to `qwen3_06b_8b` and
`qwen3_06b_32b`, and `shared_qwen_pipeline: true` in the run's runtime.json):

1. One frozen validation-answer producer; both consumers verify the same exact tokens.
2. Both pairs pass real GPU smoke and longest-production-shard capacity tests.
   Exact encoded train/validation shard hashes must match across the two pairs.
3. One **four-GPU** SLM pool produces shared features. Four persistent workers
   dynamically claim remaining shards, longest estimated attention cost first.
4. After that pool completes, **two GPUs per teacher** independently generate
   8B/32B margin labels. These stages strictly require existing SLM features.
5. Each pair independently runs two concurrent LR-search lanes (one GPU each),
   validation selection, then one final refit and automatic checkpoint publication.
   A single final refit uses one GPU; reserving two does not imply DDP training.

`feature_pool.py` invokes the same `train.py` extraction implementation with
`--mode slm` or `--mode teacher`. Models remain loaded across claimed shards.
Process-lifetime file locks prevent duplicate claims; worker death releases locks
without a lease timeout. Completed record files survive an interrupted shard.
Cache corruption fails explicitly. All data, cache, tensors and logs stay on work.
The queue follows the historical dynamic-claim approach, replacing timed leases
with process-lifetime locks; no claim that every workload has been speed-optimal.
Historical margin semantics remain raw-prefix, fresh teacher top-1, FP32
`-expm1(logit_slm_candidate - max_logit)`. Unknown teacher outcomes are never
assumed to have zero margin. Existing two-device CUDA and actual-prefix tests,
resume tests and no-synthetic-EOS validation checks remain mandatory.


After each Qwen checkpoint is published, a separate two-GPU evaluation job runs
only GSM8K, LiveCodeBench, BBH and MMLU-Pro from the frozen test release. Two task
lanes use one GPU each. The published checkpoint is registered by SHA256 and the
[archived HF evaluator](../archive/hf_eval/) is frozen at that publication commit. Each task first runs
the existing 64-token GPU smoke, then uses the user-fixed threshold **0.2** for both routers on all four tasks.
There is no test-threshold calibration. Full test generation
keeps the public greedy/repetition-1.1/32768-total-context protocol, followed by
public grading/reporting. Calibration never reads test answers. LiveCodeBench
requires the bubblewrap preflight; generated code is never run unsandboxed.
Outputs stay in the pair's `evaluation/` directory on work. Reports are not
claimed complete until every selected test record has generated and graded.


Reproducible cluster launch from the Git checkout (all paths below are on work):

```bash
python3.11 tools/slurm/launch.py init --root /work/new_run \
  --benchmark-root /work/benchmarks/balanced20_v1/development \
  --reuse-downloads /work/completed_downloads \
  --import-responses-from /work/previous_qwen8_pair
python3.11 tools/slurm/launch.py check-slm --root /work/new_run
# After the independent four-GPU SLM gate passes, release corpus preparation and
# shared training features immediately, without waiting for teachers/validation.
python3.11 tools/slurm/launch.py start-slm --root /work/new_run
python3.11 tools/slurm/launch.py check --root /work/new_run
# Wait for both checked jobs: real GPU extraction/search/resume, public routing
# smoke, all four test preparations, and isolated code-grading imports.
python3.11 tools/slurm/launch.py start --root /work/new_run
```

`completed_downloads` contains the two pair directories and their verified
`downloads.json`, produced by the public preprocessing download command. Omit
`--import-responses-from` to generate fresh canonical validation responses.
`start` requires that the frozen commit is published as GitHub main and both
actual gates passed; it refuses duplicate submissions. No private bootstrap or
local-only worker script is required. Model/data identity is rechecked before use.
Runtime and publication receipts record exact commits, jobs and artifact hashes.
The check isolates budget generation and optimizer phases in separate processes:
emptying CUDA memory alone does not release the parent context on exclusive GPUs.

The early SLM path uses `train.py prepare --train-only`: no teacher weights and
no generated validation answers are required. It still applies the same frozen
validation/test decontamination and training-length policy. CPU corpus generation
runs first, then a longest-training-shard SLM capacity gate and the four-worker
pool. Both teacher preparations must match the early encoded training shard hashes
exactly. Validation features are added once after the shared answers are available.
All check/start stages require the frozen commit to match published GitHub main.


If teacher/evaluator code needs a later repair while the shared SLM producer is
already running, initialize a fresh run with `--shared-slm-root /work/slm_run`.
It references the original shared cache, corpus, encoded training shards and job
receipt; it does not resubmit SLM extraction or modify that frozen producer.
Both teacher inputs must still match the producer's training shard hashes exactly.

When replacing training preprocessing, use a fresh run root and
`launch.py init --shared-development-root /path/to/previous/run` to retain the
existing validation producer/cache. Do not reuse its old training corpus. Run
`check-slm` then `start-slm`: CPU preparation can run while the four-GPU gate queues,
and SLM extraction depends on both. Run `check` and then `start` after both pair
gates pass. Frozen validation inputs and generated-token cache bindings are still verified.
