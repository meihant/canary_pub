# Router SFT data and generation

This directory contains the annotated datasets and a rule-only data-generation
workflow: screen question pairs, scan disagreements, intervene, and grade.
All existing annotations retain their original labels,
responses and token IDs. New runs write to a separate work directory.

```text
sft/
├── sft_data/
│   ├── bespoken-e2e-60/       # R2R-format features, E2E labels and original responses
│   └── manual_check/         # Manual review worksheets and assistant annotations
└── sft_data_generation/
    ├── data_preprocessing/   # Screening code and preserved question pools
    ├── find_disagreements.py
    ├── generate_end2end.py
    └── grade_rules.py
```

| Script | Responsibility |
| --- | --- |
| [data_preprocessing/screen.py](sft_data_generation/data_preprocessing/screen.py) | Prepare source questions and verifiers, generate the SLM answers, retain verified errors, then generate and retain verified LLM successes. Imports the same grade_rules.py used below. |
| [find_disagreements.py](sft_data_generation/find_disagreements.py) | Replay every original SLM prefix through the LLM. Save all top-1 disagreements, their positions and LLM top-five tokens. No top-k or semantic filtering. |
| [generate_end2end.py](sft_data_generation/generate_end2end.py) | Replace exactly one token with the recorded LLM token, let the SLM finish, invoke the rule grader, and optionally extract features in the official R2R Parquet schema. |
| [grade_rules.py](sft_data_generation/grade_rules.py) | Grade complete responses using reference answers or original tests. Supports arbitrary question IDs and dataset sizes. Can also regrade saved continuations independently. |

The default pair is Qwen3-0.6B / Qwen3-8B, with greedy decoding, thinking enabled,
BF16 and a total context limit of 32,768 tokens. Repetition penalty 1.1 applies
only to generated tokens, including the saved generated prefix. The custom vLLM
processor excludes the question/chat prompt; built-in repetition penalty is 1.
Scanning defaults to batch 64. Continuations use continuous request admission,
batch 512, CUDA Graphs, prefix caching and chunked prefill. These are maxima;
actual concurrency depends on KV capacity and prefix lengths.

## Environment

Use Linux, Python 3.11 or newer, a CUDA-enabled PyTorch/vLLM installation for
generation, and `bwrap` (bubblewrap) for candidate-code isolation. The inspected
runtime uses vLLM 0.22.1, Transformers 5.6.2, PyArrow 25.0.1 and Datasets 5.1.0.
The rule parser versions used for regression are Math-Verify 0.8.0, SymPy 1.14.0,
latex2sympy2_extended 1.10.2 and antlr4-python3-runtime 4.13.2.

```bash
python -m pip install 'vllm==0.22.1' 'transformers==5.6.2' \
  'pyarrow==25.0.1' 'datasets==5.1.0' \
  'math-verify==0.8.0' 'sympy==1.14.0' \
  'latex2sympy2_extended==1.10.2' 'antlr4-python3-runtime==4.13.2'
```

The vLLM v1 logits-processor interface is version-sensitive. Model and tokenizer
configurations, installed package versions, decoding settings and script hashes
are recorded for each new run; resume rejects changed inputs/configuration.
Pin model revisions with `--slm-revision` and `--llm-revision` for remote models.
Immutable local model directories are also supported.

The code sandbox exposes only read-only system libraries and a temporary solution
directory, with no network or user files. It imposes CPU, wall-time, memory and
output limits. `CANARY_CODE_PYTHON` defaults to `/usr/bin/python3.11`; select an
installed system interpreter under `/usr` if needed. `CANARY_GRADE_SCRATCH` can
point to writable scratch space. There is no unsandboxed execution fallback.

## Input records and generic verifiers

For raw source data, start with the [preprocessing workflow](sft_data_generation/data_preprocessing/README.md).
Its paired export already has the fields below. The screening archives moved into
that folder retain their original data and grading versions; they were not regraded
as part of the directory move.

Supply a JSONL or gzipped JSONL file with one record per question:

```json
{
  "question_id": "example-math-1",
  "data_id": 1,
  "domain": "math",
  "question": "Return the final answer in \\boxed{}. What is 1+2?",
  "prompt_token_ids": [151644, 872],
  "original_slm": {
    "output": "<think>...</think>\\boxed{4}",
    "output_token_ids": [1, 2, 3],
    "finish_reason": "stop"
  },
  "original_llm": {
    "output": "<think>...</think>\\boxed{3}",
    "finish_reason": "stop"
  },
  "verifier": {"kind": "exact_scalar", "gold": "3"}
}
```

The token lists above illustrate the fields only. Use the exact saved IDs from
the original generation; never tokenize the displayed output and assume it
recreates the original trace. If supplied, `prompt_token_ids` must exactly match
the current thinking-enabled chat template. The original prompt SHA256 is also
checked when available. SLM and LLM token vocabularies must agree.

Verifiers may be inline or in a JSON file passed through `--verifiers`:

```json
{"verifiers": {"example-math-1": {"kind": "exact_scalar", "gold": "3"}}}
```

Each verifier can include `problem_sha256`, the SHA256 of the exact UTF-8
question text. A mismatched hash stops the run. No verifier dispatch depends on
the 60 published question IDs. The bundled
[metadata/verifiers.json](sft_data/bespoken-e2e-60/metadata/verifiers.json)
contains the reference/test data for reproducing that particular set.

| Kind | Required data | Rule |
| --- | --- | --- |
| `exact_scalar` | `gold`: explicit scalar answer | Finite, real closed-expression comparison with Math-Verify/SymPy. |
| `symbolic` | `gold`: explicit mathematical answer | Symbolic equivalence, sets and closed matrices; supplementary format adapters and exact integer inequality witnesses. |
| `choice` | `gold`: option label; `labels`: allowed labels | Final label equality, formatting normalization, or a uniquely matching numeric option. Suitable for science/logic multiple-choice tasks. |
| `exact_text` | `gold`: exact task-defined target | Exact final-text equality, with no invented aliases or semantic judgment. |
| `code` | `fixture` with original tests | Sandboxed STDIO, function-call, or original assertion/property tests. |

STDIO example:

```json
{"kind":"code","fixture":{"kind":"stdio","policy":{"mode":"tokens","case_insensitive":false},"tests":[{"input":"1 2\n","output":"3\n"}]}}
```

Function example:

```json
{"kind":"code","fixture":{"kind":"function","fn_name":"add","tests":[{"args":[1,2],"expected":3}]}}
```

An original property/assertion harness uses `fixture.kind="assertions"` and
`tests=[{"code":"assert square(3) == 9", "input":""}]`. Use actual source
tests/checkers; do not create expected results by inspecting a candidate.
For STDIO float comparison, explicitly set `mode="absolute"` or
`"absolute_relative"`, an `epsilon` string and `source_specification` citing the
original tolerance rule. No tolerance is guessed. The scalar and symbolic paths
do not infer missing units or repair a candidate's mathematics.

Without an explicit verifier, `reference`/`source_response` with a boxed final
answer or `test_cases` with original inputs/outputs can use the conservative
engineering adapters. Function fixtures require an unambiguous source signature
and corroborated argument encoding. Unsupported proofs, open-ended answers,
multipart alignment or missing reference/tests are rejected before generation;
they require a task-specific deterministic verifier. No LLM judge is invoked.

## Run the pipeline

From the repository root, with model downloads available:

```bash
export CANARY_SFT_WORK=/path/to/new-sft-run
export QUESTIONS=sft/sft_data/bespoken-e2e-60/metadata/questions.jsonl.gz
export VERIFIERS=sft/sft_data/bespoken-e2e-60/metadata/verifiers.json

python sft/sft_data_generation/find_disagreements.py \
  --questions "$QUESTIONS" --output "$CANARY_SFT_WORK/scan" \
  --slm Qwen/Qwen3-0.6B --llm Qwen/Qwen3-8B --batch 64

python sft/sft_data_generation/generate_end2end.py run \
  --questions "$QUESTIONS" --verifiers "$VERIFIERS" \
  --scan "$CANARY_SFT_WORK/scan" --output "$CANARY_SFT_WORK/e2e" \
  --slm Qwen/Qwen3-0.6B --batch 512 --workers 8 \
  --r2r-output "$CANARY_SFT_WORK/r2r"
```

`run` first checks that each original SLM response is incorrect and the original
LLM response is correct under the same verifier. It then runs generation in a
subprocess, waits for all continuations to finish, grades them and optionally
exports R2R features. The generation subprocess exits before feature replay, so
vLLM and the Transformers feature model do not share a GPU allocation at once.
Omit `--r2r-output` to retain complete labeled responses without feature export.

For multiple GPU workers, assign each process one visible GPU and pass the same
`--num-shards N` with a different `--shard-index 0..N-1` to both scripts. Outputs
are separated by rank; every selected question retains all of its disagreements.
`--tensor-parallel-size` is available when one model needs multiple GPUs.
This portable version shards by question hash; it does not reproduce the archived
cluster-specific global work-stealing scheduler. Resume reuses complete chunks.

To regrade existing continuations without any GPU generation:

```bash
python sft/sft_data_generation/grade_rules.py \
  --questions "$QUESTIONS" --verifiers "$VERIFIERS" \
  --rollouts "$CANARY_SFT_WORK/e2e/rank-0/rollouts" \
  --output "$CANARY_SFT_WORK/regraded" --workers 8
```

## Labels and exports

The reference trace is always the original SLM output. At position `p`, an
intervention is `original_slm_tokens[:p] + [llm_token] + slm_continuation`.
There is one intervention per rollout; subsequent tokens all come from the SLM.
An LLM EOS replacement stops immediately. A full context also stops immediately.

Only text after the last closing `</think>` is eligible for grading. When several
final boxed answers or Python blocks exist, the last candidate in textual order
is selected before checking correctness. No answer is selected because it passes.
Missing/unparseable answers, syntax errors, runtime exceptions and candidate
execution limits are negative. A boxed numeric arithmetic equality may use its
explicit numeric RHS; no new answer or program is synthesized.

| Outcome | `useful_label` / R2R `divergent` |
| --- | --- |
| `correct` | 1 |
| `incorrect` | 0 |
| `context_limit` | 0; preserved as a distinct outcome |

Missing parser packages, sandbox setup failures and invalid reference fixtures
stop the workflow; they are not silently converted to candidate failures.
Final answer correctness is conditional on the supplied reference/tests. Passing
the supplied code tests does not establish correctness for every possible input.

The R2R export copies the schema from the published Parquet template (override
with `--schema-template`). It retains the ten official columns and sparse
disagreement-only rows. `token_id` is the last consumed input position; the
intervention is at `token_id + 1`. `small_token` and top-100 logits are raw SLM
features, before repetition penalty. Metadata separately records the actually
decoded SLM token and the intervening LLM token. No future token enters a feature.
The label is end-to-end usefulness, distinct from official R2R local semantic
divergence. New feature replay records its own backend provenance; historical
features and labels are not overwritten or presented as a bit-identical rerun.

The three scripts consolidate the final deterministic-v6, engineering rescue,
last-final-candidate, numeric-RHS extraction and three-outcome policies. Historical
audits tied to exact question/answer hashes are not generic inference rules and
are not used as shortcuts for new questions.
