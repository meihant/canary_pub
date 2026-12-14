# Bespoke35k screening index

This directory contains sample locations, labels, summary statistics and decoding configuration only. Full model responses, thinking, token IDs and detailed grading evidence remain in local run artifacts.

Load the pinned source revision in config.json, select the zero-based row in source_file, then verify the SHA256 of its original user prompt against question_sha256. The two stages use identical decoding. Only confirmed SLM errors enter the first index; only confirmed LLM successes on those errors enter the second. Unknown cases are excluded.
Inference uses vLLM; floating-point kernels may differ from the collaborative evaluator.
