# Bespoken E2E annotations: 60 questions

This is the complete 84,513-point intervention dataset: 20 math, 20 code and
20 general-reasoning questions. The main `data/train-*.parquet` files have the
same ten column names, Arrow types and feature widths as the official R2R
Qwen3-0.6B/Qwen3-8B dataset. No top-k filtering or new sampling is applied.

```python
from datasets import load_dataset
data = load_dataset("parquet", data_files={"train": "data/train-*.parquet"})["train"]
```

`divergent=1` means the original SLM answer was wrong and replacing one token
with the recorded LLM token made the SLM continuation deterministically correct.
Both incorrect and context-limit outcomes are 0. This is an end-to-end usefulness
target, not the official R2R local semantic-divergence target. Three-way outcomes
are preserved in `metadata/interventions.jsonl.gz`.

All rows are selected disagreements (`mask=1`, `mismatch=1`). The reference trace
is the original SLM output. The original R2R data instead follows LLM traces.
Raw SLM candidates in `small_token` match the checkpoint feature contract;
the original repetition-penalized SLM token and intervening LLM token are recorded
separately. Do not recompute intervention eligibility from the raw candidate.

The R2R state offset is preserved: `real_token` is consumed at `token_id`, and
the predicted/intervened token is at `token_id + 1`. Metadata also records the
zero-based output position and stable `request_id`. Sparse token positions are
intentional; untested positions are not assigned invented labels.

The hidden states, top-100 logit values, raw candidate tokens and binary labels
are exactly those used to train the published bespoken-e2e checkpoint. Missing
top-100 indices are reconstructed with the frozen vocabulary head and checked
against every original logit value. No answers or end-to-end labels are regenerated.

`metadata/questions.jsonl.gz` contains the questions and original SLM/LLM answers.
`end2end_gold/` preserves the original complete continuations, grades, token IDs
and grading provenance, moved from the earlier publication without changing blobs.
All 60 questions are training data; evaluation remains the external official R2R
test. No judge predictions, comparison reports or official test scores are added here.
