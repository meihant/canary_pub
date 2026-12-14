# End-to-end token intervention gold: 330 questions

`questions-*.jsonl.gz` and `outcomes-*.jsonl.gz` use the original 60-question
JSONL record layout, four-digit shard numbers, gzip level 6 and a 24 MiB
compressed-file cap. Historical shards are copied byte for byte; new shards
continue their numbering. All 446,249 intervention points are included.

Question rows include original SLM/LLM responses and baseline grades. Outcome
rows include the complete `full_response`, `continuation_token_ids`, token
choices, source/prefix/continuation fingerprints and deterministic grades.
The output token sequence is original_slm.output_token_ids[:position] +
[llm_token] + continuation_token_ids. Only correct outcomes are positive.

As in the original scan, `filtered` records the top-five heuristic; it does
not exclude that row from end-to-end generation. Individual elapsed_seconds
were not measured in the new async runtime and are null. Historical regrading
fields are optional; no previous grades or timing measurements are invented.
Grader policy identifiers preserve the actual version used for each batch.
