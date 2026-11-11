# Runtime router weights

The four router variants share the same architecture and feature contract:

| File | Training source | Input standardization |
| --- | --- | --- |
| `stratos_standardized.pt` | Stratos | Training-fitted mean and standard deviation |
| `stratos_unstandardized.pt` | Stratos | Identity: mean 0, standard deviation 1 |
| `native_three_standardized.pt` | Three-source corpus | Training-fitted mean and standard deviation |
| `native_three_unstandardized.pt` | Three-source corpus | Identity: mean 0, standard deviation 1 |

Stratos refers to `bespokelabs/Bespoke-Stratos-35k`. The three-source corpus
combines that source with `bhheo/nvidia_open_reasoning_balanced_100k` and
`OpenDataArena/ODA-Mixture-500k`. No source data is included here.

All variants retain the post-projection LayerNorm. Disabling input
standardization does not remove that layer. Each checkpoint contains its
architecture, parameters, and mean/std buffers. Load it with
`comb_jellies.r2r_disagreement_head.load` from `train/code` or the evaluation code.
The loaded model returns a logit; apply sigmoid to obtain the disagreement score.

`normalization.pt` contains the mean and standard-deviation tensors from
`stratos_standardized.pt` only. Each router already applies its own buffers
internally; do not standardize inputs a second time or substitute another
variant's normalization tensors.

`routers.json` records each variant's name, checkpoint filename, input
standardization flag, feature version, and SHA256. Filenames in that registry
are relative to this directory.

These files contain runtime tensors and architecture fields only. Experiment
metadata and machine-specific paths have been removed without changing tensor
values. The repository release manifest records the published file hashes.
