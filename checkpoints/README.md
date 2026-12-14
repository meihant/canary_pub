# Runtime router weights

All checkpoints contain inference tensors and architecture fields only.
Training records, evaluation results, logs, optimizer states, and machine paths are omitted.

| Router | Input standardization | Prediction target |
| --- | --- | --- |
| `stratos_standardized` | Training-fitted mean/std | `next_token_argmax_disagreement` |
| `stratos_unstandardized` | Identity | `next_token_argmax_disagreement` |
| `native_three_standardized` | Training-fitted mean/std | `next_token_argmax_disagreement` |
| `native_three_unstandardized` | Identity | `next_token_argmax_disagreement` |
| `stratos_512` | Training-fitted mean/std | `next_token_argmax_disagreement` |
| `stratos_512_wide` | Training-fitted mean/std | `next_token_argmax_disagreement` |
| `stratos_entropy` | Training-fitted mean/std | `next_token_argmax_disagreement` |
| `qa10_epoch10` | Training-fitted mean/std | `next_token_argmax_disagreement` |
| `native_three_official_finetuned` | Training-fitted mean/std | `official_r2r_semantic_divergence` |
| `stratos_margin` | Training-fitted mean/std | `relative_teacher_probability_margin` |
| `stratos_margin_official_finetuned` | Training-fitted mean/std | `official_r2r_semantic_divergence` |
| `stratos_margin_upsampling_natural_step1000` | Training-fitted mean/std | `relative_teacher_probability_margin` |
| `stratos_margin_upsampling_positive25_step100` | Training-fitted mean/std | `relative_teacher_probability_margin` |
| `stratos_margin_upsampling_positive40_step100` | Training-fitted mean/std | `relative_teacher_probability_margin` |
| `native_three_margin` | Training-fitted mean/std | `relative_teacher_probability_margin` |
| `native_litecot_margin` | Training-fitted mean/std | `relative_teacher_probability_margin` |
| `native_litecot_margin_r2r300` | Frozen parent mean/std | `official_r2r_semantic_divergence` |
| `native_three_margin_r2r300` | Frozen parent mean/std | `official_r2r_semantic_divergence` |
| `native_three_margin_official_finetuned` | Training-fitted mean/std | `official_r2r_semantic_divergence` |
| `bespoken-e2e` | Frozen parent mean/std | `one_token_intervention_end_to_end_correctness` |
| `e2e` | Snapshot-fitted mean/std | `one_token_intervention_end_to_end_correctness` |
| `native_three_margin_e2e300` | Frozen parent mean/std | `one_token_intervention_end_to_end_correctness` |

Stratos uses `bespokelabs/Bespoke-Stratos-35k`. The three-source corpus also
uses `bhheo/nvidia_open_reasoning_balanced_100k` and `OpenDataArena/ODA-Mixture-500k`.
Official fine-tuning variants use the public R2R router training labels.

`bespoken-e2e` fine-tunes the Bespoke-Stratos router on the
[60-question end-to-end annotations](../archive/sft/sft_data/bespoken-e2e-60/):
84,513 disagreement states from 20 math, 20 code and 20 general-reasoning
questions. A positive label means replacing one SLM token with the recorded
LLM token made the SLM continuation deterministically correct; incorrect and
context-limit outcomes are negative. The parent mean/std and base models stay
frozen. The fixed epoch-5 head uses all 60 questions for training, with no
test-based checkpoint or threshold selection.

The relative teacher margin is `1 - p_L(s) / p_L(argmax_L)`, where `s` is the small
model's greedy candidate. Its sigmoid predicts that continuous target. Official
fine-tuning changes the supervision to semantic-divergence labels; the remaining
classifiers, except `bespoken-e2e`, `e2e` and `native_three_margin_e2e300`, predict raw next-token argmax disagreement.
`bespoken-e2e` estimates final correctness after a one-token intervention.
These targets differ.

The 512 variants use sampled training states; other Stratos variants use all eligible
states. The wide variant uses hidden widths 2048 and 1024. The entropy variant adds
raw full-vocabulary entropy in nats as a fourth input feature. Architecture and feature
contracts are embedded in each checkpoint; do not interchange their input layouts.

Load with [`tools.evaluation.load_checkpoint`](../tools/evaluation.py) from the repository root. The model returns
a logit; apply sigmoid for its score. Each router applies its own mean/std internally.
Do not standardize the input a second time. `normalization.pt` belongs only to the
default Stratos standardized router.

`routers.json` records file hashes and runtime configuration. Newly added checkpoints
have no inherited deployment threshold: use independent calibration or an explicit
threshold with the evaluation entry point. No test metrics are distributed here.

Select `--router bespoken-e2e` in the evaluation entry point. Its classification
cutoff is logit 0 (sigmoid 0.5); an explicit `--threshold 0.5` uses that cutoff.
No task-specific deployment threshold has been calibrated for this variant.
The standard loader also works directly:

```python
from tools.evaluation import load_checkpoint as load

head, metadata = load("checkpoints/bespoken-e2e.pt", device="cpu")
# x: hidden state (1024), raw top-100 logits, raw candidate embedding (1024).
logits = head(x)
use_llm = logits >= 0
```

`e2e` uses the same router architecture with random initialization and trains on the [2026-11-25 completed E2E snapshot](../archive/sft/sft_data/bespoken-e2e-330/snapshots/20261125/). The snapshot contains 257,463 intervention states across 201 questions. It includes the original 60-question set and only completed, deterministically graded new continuations. Pending continuations are excluded. Correct=1; incorrect/context_limit=0. Mean/std are fitted only on these training features; the SLM stays frozen. The fixed schedule is five epochs, learning rate 3e-4 and batch 4096, with no test-based selection. Load `checkpoints/e2e.pt` with the standard loader. No deployment threshold has been calibrated.

`native_three_margin_e2e300` continues `native_three_margin.pt` on 300 questions from the [complete 330-question E2E annotations](../archive/sft/sft_data/bespoken-e2e-330/), using all 398,005 disagreement states in those questions. Each domain (math, code, general_reasoning) contributes 100 training questions; the remaining 10 per domain are held out. Within each domain, sort the hexadecimal SHA256 digest of `42:domain:question_id` and select the first 100; selection does not use outcomes. Only a deterministically correct full continuation is positive; incorrect and context_limit are negative. The parent mean/std and SLM stay frozen. The fixed training schedule is five epochs, learning rate 3e-5, batch 4096 and unweighted BCE, with no heldout-based checkpoint or threshold selection. The parent may have seen these questions during pretraining. Load `checkpoints/native_three_margin_e2e300.pt` with the standard loader; sigmoid of its logit estimates final correctness after the recorded one-token LLM intervention. No deployment threshold is calibrated.

`native_three_margin_r2r300` continues `native_three_margin.pt` on 300 complete questions from the [official R2R training split](https://huggingface.co/datasets/nics-efc/R2R_Router_Training_Qwen3-0.6B_Qwen3-8B/tree/58a7c00d384bdd4dadd9e98b601b4b50d4959f12), using all 2,179,390 eligible states (`mask == 1`, binary `divergent`). Choose the first 300 groups ranked by SHA256 of `42:prompt_hash` from the existing 2,408-group training partition; the 200 internal validation groups remain excluded from optimization. Training-question selection does not use outcomes. Exact official-test prompt matches are excluded; parent pretraining exposure is not removed. The parent mean/std and SLM stay frozen. Search learning rates 1e-5, 3e-5 and 1e-4 at epochs 1, 3 and 5, using batch 4096 and unweighted BCE. Select by AP, then ROC-AUC on raw token disagreements of the 200 held-out training questions. The selected learning rate is 0.0001 at epoch 3. The official test is never used for checkpoint or threshold selection. This router predicts official semantic divergence. Load `checkpoints/native_three_margin_r2r300.pt` with the standard loader. No deployment threshold is calibrated.

`native_litecot_margin` is trained from a fresh router initialization on the original three-source native reasoning corpus plus [LiteCoT / SmallThoughts](https://huggingface.co/datasets/SmallDoge/SmallThoughts/tree/8fdc9afef80403b7c50ebb4356dd7878d3218d37). It predicts the same continuous teacher margin, `1 - p_8B(SLM top1) / p_8B(LLM top1)`, from raw unpenalized logits. The language models remain frozen. Full assistant reasoning and final answers are preserved, with native delimiters mapped to Qwen thinking tags. Surviving original feature and margin caches are reused after identity checks. Missing original features and their corresponding margins are recomputed together with the same frozen models on hash-identical original prefixes, preserving historical artifacts. LiteCoT question overlaps with all three original sources and internal duplicates are removed using normalized exact and token-5gram Jaccard >=0.8 matching. All original and added rows are checked against protected benchmarks, GSM8K test and official R2R test. Four GPUs use a dynamic extraction queue and train-only FP64 normalization; DDP preserves global effective batch 65536. The mixed training pool has 454,694 original traces and 55,164 LiteCoT traces (2,447,947,433 eligible token states). Question-group validation holds out 500 LiteCoT groups and 1,000 additional original groups. Fit normalization only on the remaining training states; use natural state frequencies without source or class oversampling. Search learning rates 1e-5, 3e-5 and 1e-4 at epochs 1, 3 and 5, using batch 65536, seed 42 and soft-label BCE. Select learning rate 0.0001, epoch 5, by minimum validation margin BCE. The official R2R test is used only for final ranking evaluation. Load `checkpoints/native_litecot_margin.pt` with the standard loader; no deployment threshold is calibrated.

`native_litecot_margin_r2r300` continues `native_litecot_margin.pt` on 300 complete questions from the [official R2R training split](https://huggingface.co/datasets/nics-efc/R2R_Router_Training_Qwen3-0.6B_Qwen3-8B/tree/58a7c00d384bdd4dadd9e98b601b4b50d4959f12), using all 2,179,390 eligible states (`mask == 1`, binary `divergent`). Choose the first 300 groups ranked by SHA256 of `42:prompt_hash` from the existing 2,408-group training partition; the 200 internal validation groups remain excluded from optimization. Training-question selection does not use outcomes. Exact official-test prompt matches are excluded from this fine-tune. The LiteCoT parent retains its frozen question-deduplication and test-protection protocol. The parent mean/std and SLM stay frozen. Search learning rates 1e-5, 3e-5 and 1e-4 at epochs 1, 3 and 5, using batch 4096 and unweighted BCE. Select by AP, then ROC-AUC on raw token disagreements of the 200 held-out training questions. The selected learning rate is 0.0001 at epoch 3. The official test is never used for checkpoint or threshold selection. This router predicts official semantic divergence. Load `checkpoints/native_litecot_margin_r2r300.pt` with the standard loader. No deployment threshold is calibrated.
