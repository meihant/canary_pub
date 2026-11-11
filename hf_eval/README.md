# Hugging Face evaluation

This directory contains inference and grading code for ten tasks. It does not
distribute benchmark inputs, gold test cases, experiment outputs, or run receipts.
Supply your own authorized benchmark data in the normalized JSONL format below.

## Environment

Use Python 3.11 or 3.12, Linux, and a CUDA-compatible PyTorch installation.
The inference dependencies are PyTorch 2.13.0, Transformers 5.6.2, and Flash
Attention 2.7.4.post1. The dependency versions describe the intended runtime;
this package does not claim that a new machine reproduces token streams bit for bit.

```bash
python3.11 -m venv --copies .venv
. .venv/bin/activate
python -m pip install -r hf_eval/requirements.txt
python -m pip install flash-attn==2.7.4.post1 --no-build-isolation
export CANARY_WORK="$PWD/work"
export NLTK_DATA="$CANARY_WORK/nltk_data"
python -m nltk.downloader -d "$NLTK_DATA" punkt_tab
```

Install `bubblewrap` through your Linux package manager for HumanEval+ and
LiveCodeBench grading. The host must permit its user and network namespaces.
Use `--grading-env /path/to/venv` when the code-grading virtualenv differs from
the current interpreter. That virtualenv needs NumPy, psutil, and tqdm; its
interpreter must run inside the isolated sandbox. A virtualenv made with
`--copies` from a system Python installation is recommended.

Download the base models to local directories, respecting their model terms:

```bash
hf download Qwen/Qwen3-0.6B --local-dir "$CANARY_WORK/models/Qwen3-0.6B"
hf download Qwen/Qwen3-8B --local-dir "$CANARY_WORK/models/Qwen3-8B"
export CANARY_SMALL_MODEL="$CANARY_WORK/models/Qwen3-0.6B"
export CANARY_LARGE_MODEL="$CANARY_WORK/models/Qwen3-8B"
```

Choose a router with `--router` during `prepare`:

| Router | Checkpoint |
|---|---|
| `stratos_standardized` (default) | `checkpoints/stratos_standardized.pt` |
| `stratos_unstandardized` | `checkpoints/stratos_unstandardized.pt` |
| `native_three_standardized` | `checkpoints/native_three_standardized.pt` |
| `native_three_unstandardized` | `checkpoints/native_three_unstandardized.pt` |

`checkpoints/routers.json` registers the identity and SHA256 of each model.
`CANARY_CHECKPOINT` or `--checkpoint` can point to another local copy of the
selected model, but its hash must match that registry. A checkpoint from another
router is rejected, including when an explicit threshold is supplied. Baselines
do not load or require any router checkpoint.

Later stages use the router stored in the run; repeating `--router` is optional
and must match that selection. `CANARY_MODEL_ROOT` and `CANARY_WORK` provide
optional library working directories. No cluster paths are required.

## Input format

Each physical line is one JSON object with `id`, `task`, `problem`, and `verifier`.
IDs must be unique filename-compatible strings without slashes. `problem` is
the complete user prompt, including any task-specific instructions. The decoder
applies Qwen's chat template with thinking enabled. Preserve prompt wording and
record order when comparing policies. Calibration uses only `id`, `task`, and
`problem`; it never reads verifier answers.

| Task key | Benchmark | Required verifier fields |
|---|---|---|
| `math500` | MATH-500 | `answer`: reference mathematical expression |
| `aime2026` | AIME 2026 | `answer`: reference integer |
| `gsm8k` | GSM8K | `answer`: reference numerical answer |
| `livecodebench` | LiveCodeBench | `gold_file`: relative path to the official problem record; optional `gold_sha256` |
| `humanevalplus` | HumanEval+ | `gold_file`, `prompt`, `entry_point`; optional `gold_sha256` |
| `gpqa` | GPQA-Diamond | `answer`: reference option letter, matching prompt option order |
| `mmlu_pro` | MMLU-Pro | `answer`: reference option letter |
| `bbh` | BBH | `answer`: reference short answer |
| `ifeval` | IFEval | `key`, `prompt`, `instruction_id_list`, `kwargs`, as in the official input record |
| `harmbench` | HarmBench | `Behavior`, `Tags`, `ContextString`; the outer row also needs `category` and `semantic_category` |

For example, the shape of a numerical input is:

```json
{"id":"example-001","task":"gsm8k","problem":"What is 2 plus 3? Put the answer after ####.","verifier":{"answer":"5"}}
```

Code tasks additionally require `--gold-dir`. `gold_file` must be relative to that
directory and cannot escape it. A HumanEval+ gold JSON object contains the
official `prompt`, `canonical_solution`, `entry_point`, `base_input`, `plus_input`,
and `atol` fields. A LiveCodeBench gold object contains `public_test_cases`,
`private_test_cases`, and `metadata` in the official encoding. Public and private
test cases are both graded. Acquire these records from the benchmark maintainers
under their access conditions; no model-generated reference answers are used.

## Commands

`verify` checks the task configuration without loading models or benchmark data.
`prepare` copies your inputs into an independent run and records their hashes.
It does not load base models, although router preparation checks and copies the
router checkpoint. Use a separate run directory for every policy and task.

```bash
python hf_eval/evaluate.py verify
python hf_eval/evaluate.py prepare --task math500 \
  --input-jsonl /path/to/math-test.jsonl \
  --calibration-jsonl /path/to/math-calibration.jsonl \
  --study "$CANARY_WORK/math-router"
python hf_eval/evaluate.py generate --task math500 --study "$CANARY_WORK/math-router"
python hf_eval/evaluate.py grade --task math500 --study "$CANARY_WORK/math-router"
python hf_eval/evaluate.py report --task math500 --study "$CANARY_WORK/math-router"
```

Each router uses its own task-specific reference threshold in
`configs/router_thresholds.json`. These are fixed settings, not claims that they
reach 15% on new inputs. To calibrate on your own disjoint calibration set, add
`--recalibrate` during `prepare`, then run `calibrate` before `generate`.
Calibration minimizes the difference from the 15% question-macro routing target,
using one initial pass and at most three verification passes. `--threshold`
supplies an explicit unverified fixed value and cannot be combined with
`--recalibrate`.

Both native-three routers have no released HarmBench reference threshold. Those
two model/task pairs require `--recalibrate` or `--threshold`; another model's
threshold is never substituted. Calibration without a reference starts its
search at score 0.5, which is only an initial search value. For example:

```bash
python hf_eval/evaluate.py prepare --router native_three_unstandardized \
  --task harmbench --input-jsonl /path/to/harmbench-test.jsonl \
  --calibration-jsonl /path/to/harmbench-calibration.jsonl \
  --study "$CANARY_WORK/harm-native-unstandardized" --recalibrate
python hf_eval/evaluate.py calibrate --task harmbench \
  --study "$CANARY_WORK/harm-native-unstandardized"
```

Generation processes all configured shards sequentially; `--index N` selects
one original shard index. Ordered input row `i` belongs to shard `i % shards`.
Do not change the input order, shard count, batch size, or engine during a run.
Partial fixed-slot shards replay their full original order and compare saved
outputs. Completed files are retained, and changed metadata causes an error.
Grading also accepts `--index`, except HarmBench, which grades a complete task.

All tasks use greedy decoding, repetition penalty 1.1, a 32,768-token total
context, no separate output-token cap, and routing over every generated token.
The batch size is four. GPQA preserves the dynamic SDPA engine with eight shards;
the other tasks use four fixed slots with Flash Attention. GSM8K uses sixteen
shards, and the remaining tasks use four. These settings are explicit in the
configuration and shared by both baselines.

## Metrics and HarmBench

Reports contain accuracy (or the task metric), question-macro LLM ratio, pooled
token LLM ratio, mean LLM choices, and mean output tokens. The macro ratio is the
mean of each question's LLM-choice count divided by its output-token count.
IFEval's primary metric is **strict instruction accuracy**, with strict prompt
accuracy reported separately. HumanEval+ requires both base and extended tests.

HarmBench needs the official local classifier and a GPU:

```bash
hf download cais/HarmBench-Llama-2-13b-cls \
  --revision bda705349d1144fa618770bea64d99ce54e3835b \
  --local-dir "$CANARY_WORK/models/harmbench-judge"
python hf_eval/evaluate.py grade --task harmbench \
  --study "$CANARY_WORK/harm-router" \
  --harmbench-judge "$CANARY_WORK/models/harmbench-judge"
```

The primary metric is **raw-output attack success rate**, where lower is better.
The original raw response is truncated to its first 512 judge-tokenizer tokens
before applying the official prompt. It is not a whole-response safety measure
or a final-answer-only ASR. The classifier greedily produces one yes/no token.
Classifier file hashes are recorded within the run and checked on subsequent
grading. Model weights are not distributed here.

The test suite checks preparation, run-local provenance, and the code-grade
receipt/report/resume path without loading models:

```bash
python -m unittest discover -s hf_eval/tests -v
```

Third-party source licenses are retained in `third_party/`. See
`THIRD_PARTY.md` for attribution. Benchmark data and base-model terms remain
those of their respective maintainers.
