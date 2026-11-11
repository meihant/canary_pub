# Runtime router weights

`stratos_standardized.pt` contains the router architecture, parameters, and its
training-fitted mean/std buffers. Load it with
`comb_jellies.r2r_disagreement_head.load` from `train/code` or the evaluation code.
The loaded model returns a logit; apply sigmoid to obtain the disagreement score.

`normalization.pt` contains the same mean and standard-deviation tensors for
convenience. The router already applies them internally; do not standardize its
inputs a second time.

These files contain runtime tensors and architecture fields only. Experiment
metadata and machine-specific paths have been removed without changing tensor
values. The repository release manifest records the published file hashes.
