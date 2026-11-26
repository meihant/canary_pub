# Bespoken E2E annotations: 330 questions

The union of the original 60 questions and 270 additional questions contains
**446,249 labeled intervention points**, with 110 questions each in math, code
and general reasoning. All original SLM answers are incorrect and original LLM
answers are correct under their recorded deterministic baseline checks.

The ten-column `data/train-*.parquet` files match the official R2R Arrow schema.
Load all shards as one training dataset:

```python
from datasets import load_dataset
data = load_dataset("parquet", data_files={"train": "data/train-*.parquet"})["train"]
```

`divergent=1` means replacing one recorded SLM token with the LLM token followed
by an SLM continuation produced a deterministically correct final answer.
`incorrect` and `context_limit` have label 0; all three outcomes remain in metadata.
This is an end-to-end usefulness label, not R2R local semantic divergence.
No top-k filtering, position cap, invented labels or duplicate questions are included.

Greedy decoding, thinking enabled, generated-token-only repetition penalty 1.1,
and a total context of 32,768 tokens are used. Models: Qwen3-0.6B and Qwen3-8B.
`token_id` indexes the last consumed token; intervention occurs at `token_id + 1`.
`small_token` is the raw SLM argmax and may differ from the repetition-penalized
reference token. Every retained point has `mask=1` and `mismatch=1`.

`metadata/questions.jsonl.gz` contains original questions and SLM/LLM answers.
`metadata/interventions.jsonl.gz` contains token positions,
choices, outcomes and labels. `discovery/` preserves the additional 270-question
scan, including top-3/top-5 membership, separately from correctness annotations.
`end2end_gold/outcomes-*.jsonl.gz` includes every complete intervention response,
continuation token IDs and grades, using the original 60-question export layout.
Both metadata files retain exactly the original field names. Batch and subdomain
provenance is separate in `provenance.json`. Historical outcome shards are reused
byte for byte. New per-request elapsed_seconds is null because it was not measured.

Original 60-question Parquet bytes and labels are unchanged. The historical
[60-question release](../bespoken-e2e-60/) remains available. General reasoning
in the new batch also includes games, discrete constraints, scheduling, allocation
and age/relational problems; subdomains are recorded. No new checkpoint, judge
experiment or router training is part of this data publication.
