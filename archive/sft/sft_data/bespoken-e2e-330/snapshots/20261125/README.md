# E2E training snapshot: 2026-11-25

This immutable snapshot contains 257,463 labeled points across 201 questions, including the original 84,513 points and 172,950 completed new continuations.

The full 330-question generation run is still incomplete. Only completed, graded continuations are included; pending points are absent, never negative. See coverage.json for per-question coverage. Completion-time selection can bias this interim sample.

The data/*.parquet files use the official ten-column R2R schema. Metadata filenames and fields match the original 60-question release. Complete intervention responses and continuation token IDs are in end2end_gold. Correct=1; incorrect/context_limit=0, with all three outcomes preserved. No top-k filtering is applied.

The e2e router is initialized randomly and trained on this entire frozen snapshot. The SLM remains frozen. This is end-to-end correctness supervision, not a local semantic label.
