# Resuming frozen teacher extraction

`tools/slurm/teacher_speed.py` provides an opt-in teacher-only accelerator for
existing c1d8f330 studies. The original pinned `train.py` remains the shared
training entrypoint. It still verifies prepared data, model weights, feature
cache hashes, labels and resume artifacts. No submitted source is edited, no
SLM features are recomputed, and completed teacher records/shards are reused.

The accelerator keeps the official model forward, BF16 weights, SDPA, causal
positions and original KV chunk boundaries. It computes top-1 once, converts
only the chosen and maximum logits to FP32, and transfers the collected small
outputs to CPU once per record. Margin subtraction and expm1 remain FP32.
It does not use full-sequence prefill, quantization, sampling or changed labels.

First run the public `tools/slurm/teacher_speed.slurm` with arguments
`PUBLISHED_CHECKOUT STUDY ORIGINAL_CHECKOUT RECEIPT benchmark` on one GPU.
The gate compares actual short through 32k training records, twice in alternating
order after warmup, requiring exact candidate/margin equality and measured speedup.
Only a matching passed receipt permits `... RECEIPT run` on two GPUs. Do not
cancel the original workers until the gate passes and a continuation is queued;
rebind downstream dependencies before cancelling a superseded job. Queue locks
prevent concurrent workers from duplicating a shard.

The candidate/feature cache is intentionally unchanged in this first accelerator;
full cache checksum and finite-feature checks remain enabled. Future I/O changes
require their own integrity checks and measurements.
