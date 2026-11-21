# Bespoke router: 60-question end-to-end fine-tuning on the official R2R test

`bespoken-e2e` starts from the unchanged Bespoke router and trains on all 84,513
raw disagreement points across all 60 questions. Verified final correctness
after an LLM one-token intervention is positive; incorrect and context-limit
outcomes are negative. There is no internal 50/10 split and no R2R-train fine-tune.
Only the router head is trained; parent normalization and the SLM remain frozen.
The fixed schedule is five epochs, learning rate 3e-5, batch 4096, unweighted BCE,
and logit >= 0. Official test metrics never select a checkpoint or threshold.

Both the parent and fine-tuned head are compared on the same 213-question official
R2R test, containing 1,476,420 eligible states. Evaluation gold is the supplied
semantic/reasoning divergence label; it is distinct from end-to-end correctness.
Reports include Precision, Recall, F1, accuracy, AP, ROC-AUC, positive prediction
rate, the full test and the token-mismatch subset. No answers are generated.

All 60 requested training questions are retained. Full-test results are accompanied
by separate exact-nonoverlap views for the new 60-question supervision and the
parent's Bespoke corpus. The previous parent audit found 98 matching test questions;
near duplicates were not checked. These are transfer results, not a claim that
the entire test was unseen by the parent. The overlap audit uses question text only.

Official cached parent logits are reused after file-hash and row-identity checks.
Every shard includes a fresh parent feature-reconstruction control. Fine-tuned
scores are saved beside the identical official row IDs and labels in compressed
NumPy files. Features preserve the parent's raw-argmax embedding and raw top-100
logit contract. The training features only read the original SLM prefix before
each divergence; they never read the intervention token or its future continuation.
