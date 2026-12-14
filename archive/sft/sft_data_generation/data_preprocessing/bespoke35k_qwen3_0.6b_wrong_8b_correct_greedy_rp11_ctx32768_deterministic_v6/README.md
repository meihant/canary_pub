# Bespoke35k screening index

This directory contains sample locations, labels, summary statistics, decoding configuration, and full original model responses. The responses/*.jsonl.gz shards include thinking, token IDs, and detailed grading evidence.

Load the pinned source revision in config.json, select the zero-based row in source_file, then verify the SHA256 of its original user prompt against question_sha256. The two stages use identical decoding. Only confirmed SLM errors enter the first index; only confirmed LLM successes on those errors enter the second. Unknown cases are excluded.
Inference uses vLLM; floating-point kernels may differ from the collaborative evaluator.

## Full responses

Each gzipped JSONL row contains id, source pointers, question_sha256, problem, decoder and slm. The paired subset additionally contains llm. Each model object retains output (verbatim, including thinking), output_token_ids, output_tokens, finish_reason, input prompt hash, generation_sha256, output_sha256 and grade. No outputs were regenerated. Join to index.jsonl by id; the memberships and original grading are unchanged. responses_manifest.json records row counts and file hashes.

Example:
```python
import gzip, json
from pathlib import Path
for path in sorted(Path("responses").glob("part-*.jsonl.gz")):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            print(row["id"], row["slm"]["output"])
            if "llm" in row:
                print(row["llm"]["output"])
```
