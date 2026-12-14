# Screening before token-level intervention

This is the upstream data-preparation stage: generate an SLM response, retain
verified SLM errors, then generate an LLM response on those questions and retain
verified LLM successes. The resulting pairs feed
[find_disagreements.py](../find_disagreements.py), followed by
[generate_end2end.py](../generate_end2end.py).

[screen.py](screen.py) is the runnable preprocessing entry point. Both screening
and end-to-end intervention import **the same [grade_rules.py](../grade_rules.py)**.
There is no second grader or LLM judge in this folder. The generation engine and
generated-token-only repetition penalty are also imported from the shared
disagreement scanner. The environment is documented in the [SFT guide](../../README.md).

## One-command workflow

Download the source dataset separately and supply a local JSONL, gzipped JSONL,
Parquet file, or directory of these files. A Bespoke-Stratos conversation record
with one user question and one assistant reference response is supported directly.
The source system field is retained as provenance but is not added to the prompt.
Input files are processed in sorted order; existing string IDs are preserved,
otherwise IDs are `source-00000`, `source-00001`, and so on.

```bash
python sft/sft_data_generation/data_preprocessing/screen.py run \
  --input /path/to/bespoke-stratos/data \
  --output /path/to/new-screening-run \
  --source-repo bespokelabs/Bespoke-Stratos-35k \
  --source-revision e25709a08e900b2b346eb67387d4c55ef64f16fb \
  --slm Qwen/Qwen3-0.6B --llm Qwen/Qwen3-8B \
  --batch 128 --workers 8
```

The source revision is recorded provenance, not a claim that local bytes were
downloaded from that revision. Each input file's SHA256 and source row are saved.
Pin model revisions with `--slm-revision` and `--llm-revision` when using Hub models.
Use immutable local model paths when running offline.

The command executes preparation, SLM generation, CPU grading, LLM generation on
SLM errors, and CPU grading sequentially within one allocation. Each generation
subprocess exits before grading and before the next model loads. Generation uses
vLLM continuous request admission, CUDA Graphs, prefix caching, greedy decoding,
thinking, BF16, a 32,768-token total window and repetition penalty 1.1 applied only
to generated tokens. Batch 128 is configurable; it is not a universal throughput
optimum. The code submits no Slurm jobs and publishes no files automatically.

## References and original tests

The [shared verifier schema](../../README.md#input-records-and-generic-verifiers)
supports math equivalence, choices, exact text, and original code tests. Generic
input records can provide an explicit verifier:

```json
{"question_id":"sum-1","question":"What is 1+2? Put the final answer in \\boxed{}.","verifier":{"kind":"exact_scalar","gold":"3"}}
```

Alternatively, pass `--verifiers /path/to/verifiers.json`, keyed by question ID,
or supply `test_cases` / `reference` / `source_response` in each input record.
Without an explicit verifier, the shared grader conservatively derives one from
source tests or a suitable boxed reference answer. It does not infer code tests
from a solution or fabricate expected outputs. Original tests must be attached
by an upstream source-data join; this entry point does not download or guess that
join. An explicit verifier with a mismatched problem hash or malformed schema
stops the run.

Unsupported automatic references, proofs and missing tests are recorded in
`prepared/unsupported.jsonl.gz` and excluded **before inference**, rather than
being counted as model failures. Code tasks require the same isolated bubblewrap
environment as end-to-end grading. Missing libraries or an unavailable sandbox
stop the workflow.

For supported tasks, outcomes use the shared policy:

| Outcome | Screening action |
| --- | --- |
| `correct` | Exclude at the SLM stage; retain at the LLM stage. |
| `incorrect` | Retain at the SLM stage; exclude at the LLM stage. |
| `context_limit` | Keep in generation/grade records and counts; exclude from the verified pair pool. |

The shared rules select the last final candidate before grading. Missing answers
or code, candidate execution errors and execution resource limits count as wrong.
A generation that reaches the total context limit remains `context_limit`.
No rule in `screen.py` overrides these decisions.

## Outputs and handoff

```text
new-screening-run/
├── prepared/                     # Eligible questions, verifiers, unsupported rows
├── slm/
│   ├── generations/              # Full responses, exact token IDs, prompt hashes
│   ├── grades/                   # Shared grader evidence for every response
│   └── export/slm_wrong.jsonl.gz
└── llm/
    ├── generations/
    ├── grades/
    └── export/slm_wrong_llm_correct.jsonl.gz
```

The paired export includes `question_id`, `data_id`, `question`, source file/row,
`verifier`, `prompt_token_ids`, `original_slm` and `original_llm`. Each model object
retains its full output, token IDs, finish reason, model and grading evidence.
The data can be consumed directly:

```bash
export PAIRS=/path/to/new-screening-run/llm/export/slm_wrong_llm_correct.jsonl.gz
python sft/sft_data_generation/find_disagreements.py \
  --questions "$PAIRS" --output /path/to/new-sft-run/scan \
  --slm Qwen/Qwen3-0.6B --llm Qwen/Qwen3-8B
python sft/sft_data_generation/generate_end2end.py run \
  --questions "$PAIRS" --scan /path/to/new-sft-run/scan \
  --output /path/to/new-sft-run/e2e --slm Qwen/Qwen3-0.6B
```

Rerun the same screening command to resume saved work. Source, model, code and
configuration identities are frozen; changed inputs require a new work directory.
Completed chunks are checked before reuse. `prepare`, `generate --phase slm|llm`
and `grade --phase slm|llm` expose individual stages with the same arguments.
Stage generation must finish before its grading starts.

## Preserved screening datasets

The four existing screening directories were moved here without changing their
79 files. These are historical exports; the move does not regenerate responses,
change labels or claim that the new shared entry point produced them. Their own
configuration and manifests describe their original grading versions.

| Export | Retained questions |
| --- | ---: |
| [Initial SLM errors](bespoke35k_qwen3_0.6b_wrong_greedy_rp11_ctx32768/) | 3,001 |
| [Initial SLM-wrong / LLM-correct pairs](bespoke35k_qwen3_0.6b_wrong_8b_correct_greedy_rp11_ctx32768/) | 2,339 |
| [Deterministic-v6 SLM errors](bespoke35k_qwen3_0.6b_wrong_greedy_rp11_ctx32768_deterministic_v6/) | 8,093 |
| [Deterministic-v6 SLM-wrong / LLM-correct pairs](bespoke35k_qwen3_0.6b_wrong_8b_correct_greedy_rp11_ctx32768_deterministic_v6/) | 5,892 |

The two deterministic-v6 exports include full original responses and token IDs.
Their `slm`/`llm` archive schema predates the new `original_slm`/`original_llm`
handoff schema. Reuse requires an explicit format conversion and validation of
references under the shared grader; a directory move alone does not revalidate
the historical pool.
