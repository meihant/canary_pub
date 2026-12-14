# Canary utilities

| Directory | Purpose |
| --- | --- |
| [canary](canary/) | Benchmark assembly, preprocessing, model access, label extraction, caches and validation metrics |
| [grading](grading/) | Task scorers and licensed third-party grading code used by [evaluation.py](../evaluation.py) |
| [vllm_duo](vllm_duo/) | Export the Canary loader at the source path required by vLLM-Duo v1.4 |
| [slurm](slurm/) | Slurm submission, GPU checks, feature workers, checkpoint publication and evaluation |
| [Training tests](../tests/training/) | CPU regression tests and the preprocessing smoke check |

Start with [train/preprocessing.py](../train/preprocessing.py) and
[train/train.py](../train/train.py) from the repository root.
[The training guide](../train/README.md) covers local and Slurm workflows.

New training snapshots include `train/`, `tools/` and `tests/training/`.
Always resume an existing study with its original frozen source.
Post-training jobs also freeze the [archived HF evaluator](../archive/hf_eval/),
published configs, grading dependencies and checkpoint registry.
