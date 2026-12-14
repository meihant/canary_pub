# Canary utilities

| Directory | Purpose |
| --- | --- |
| [canary](canary/) | Benchmark assembly, preprocessing, model access, label extraction, caches and validation metrics |
| [grading](grading/) | Task scorers and licensed third-party grading code used by [evaluation.py](evaluation.py) |
| [vllm_duo](vllm_duo/) | Export the Canary loader at the source path required by vLLM-Duo v1.4 |
| [slurm](slurm/) | Slurm submission, GPU checks, feature workers, checkpoint publication and evaluation |
| [Code tests](../code_tests/) | Unit tests, regression tests and smoke checks for training, inference and scoring |

Start with [train/preprocessing.py](../train/preprocessing.py) and
[train/train.py](../train/train.py) from the repository root.
See the [training commands](../README.md#train) and [Slurm setup](slurm/environment/README.md).

Training snapshots include the `test_train_*.py` checks and
`smoke_preprocessing.py` from `code_tests/`.
Always resume an existing study with its original frozen source.
Post-training jobs also freeze the [archived HF evaluator](../archive/hf_eval/),
published configs, grading dependencies and checkpoint registry.
