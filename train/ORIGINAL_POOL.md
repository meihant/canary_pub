# Four-GPU Qwen teacher continuation

Both pairs use the original teacher forward and frozen `train.py`. The launcher
can resume the c1d8f330 studies without invalidating the shared 0.6B features.
The original feature pool assigns the most expensive remaining shards first.
Each worker owns one GPU and checks existing labels before resuming.

For a frozen study under ROOT/PAIR, export this commit's `tools/slurm` and `tools/canary` under
RUN/repository and record the commit in RUN/SOURCE_LOCK.json. Use absolute
paths and a fresh RUN. Run the following once for each active pair.

```bash
python3.11 "$RUN/repository/tools/slurm/original_pool.py" schedule "$ROOT" "$PAIR" "$RUN"
```

Inspect RUN/PAIR/chain.json and verify Slurm dependencies. Retire superseded
pending fit/evaluation jobs and release the held teacher with
`scontrol release JOB_ID`. Leave the old two-GPU teacher running. The new job
checks all four devices, model hashes, study and queue before stopping the old
workers. A batch signal five minutes before the extraction time limit requests
a requeue with the same job ID if extraction is still incomplete.

| Pair | Teacher time | Published file under checkpoints/ |
| --- | --- | --- |
| qwen3_06b_8b | 30 hours | native_margin_three_0.6_8B.pt |
| qwen3_06b_32b | 60 hours | native_margin_three_0.6_32B.pt |

The 8B job fits normalization on one GPU and starts its own search immediately.
After the 32B teacher finishes, a CPU job checks that both plans, training rows,
SLM references and candidates match. It reuses only the 8B mean and standard
deviation, counting 32B disagreements from its own labels. If those statistics
are unavailable or the inputs differ, the CPU job computes them independently.
Neither pair waits for the other.

The three learning rates train concurrently on
one GPU each, with a cap of four trials for larger grids. The final job runs the same search entrypoint,
which reuses completed trials and selects by validation soft BCE. It then
refits on one GPU. A CPU job publishes the validated final head, metadata,
registry and manifest, verifies the remote SHA256, and writes published.json.
The workflow ends after remote verification. The validation split is used
for model selection. No test set is run.
