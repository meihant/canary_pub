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
| `native_three_margin_official_finetuned` | Training-fitted mean/std | `official_r2r_semantic_divergence` |

Stratos uses `bespokelabs/Bespoke-Stratos-35k`. The three-source corpus also
uses `bhheo/nvidia_open_reasoning_balanced_100k` and `OpenDataArena/ODA-Mixture-500k`.
Official fine-tuning variants use the public R2R router training labels.

The relative teacher margin is `1 - p_L(s) / p_L(argmax_L)`, where `s` is the small
model's greedy candidate. Its sigmoid predicts that continuous target. Official
fine-tuning changes the supervision to semantic-divergence labels; the remaining
classifiers predict raw next-token argmax disagreement. These targets differ.

The 512 variants use sampled training states; other Stratos variants use all eligible
states. The wide variant uses hidden widths 2048 and 1024. The entropy variant adds
raw full-vocabulary entropy in nats as a fourth input feature. Architecture and feature
contracts are embedded in each checkpoint; do not interchange their input layouts.

Load with `comb_jellies.r2r_disagreement_head.load` from `train/code`. The model returns
a logit; apply sigmoid for its score. Each router applies its own mean/std internally.
Do not standardize the input a second time. `normalization.pt` belongs only to the
default Stratos standardized router.

`routers.json` records file hashes and runtime configuration. Newly added checkpoints
have no inherited deployment threshold: use independent calibration or an explicit
threshold with the evaluation entry point. No test metrics are distributed here.
