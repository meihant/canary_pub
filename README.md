# Canary

Canary aims to **speed up LLM inference** while preserving answer quality.
A small model proposes each token. A lightweight router calls the large model
when it expects the large model to make a better choice.

The default [Native Margin Three checkpoint](checkpoints/native_margin_three_0.6_8B.pt)
routes between Qwen3-0.6B and Qwen3-8B. Both models stay frozen.

## Inference

### Setup

From the repository root, use Bash, Git, Python 3.11 with pip and venv,
Apptainer and one NVIDIA GPU. HumanEval+ grading also requires bubblewrap
and Linux user namespaces.

```bash
export CANARY_WORK=/path/to/work/canary
SWEEP_PAIRS=qwen8 bash download.sh
bash install_container.sh
```

[install_container.sh](install_container.sh) pairs `vllm/vllm-openai:v0.12.0`
with [vLLM-Duo v1.4](https://github.com/meihant/vllm-duo/commit/c7ed93e1acac18f400b466ec46fd8c568c1b3830).
[download.sh](download.sh) prepares the four [balanced20_v1](train/configs/benchmark_default.json)
tasks, grading files, timing prompts, model weights, routers and offline wheels.
The example selects Qwen3 0.6B → 8B. See [SWEEP.md](SWEEP.md) for all three
pairs, the fixed 32B comparison and the Fox job array.

### Canary router

Set the shared arguments once, then run any of the four commands in the same shell.

```bash
args=(
  --runtime "$CANARY_WORK/vllm-duo"
  --small-model "$CANARY_WORK/models/Qwen3-0.6B"
  --large-model "$CANARY_WORK/models/Qwen3-8B"
  --checkpoint checkpoints/native_margin_three_0.6_8B.pt
  --benchmark-root "$CANARY_WORK/benchmarks/balanced20_v1/development"
  --router canary --threshold 0.2 --max-num-seqs 16
  --max-num-batched-tokens 32768 --max-cudagraph-capture-size 1024
  --queued-flush-positions 256 --queued-wait-rounds 4
)

bash run.sh baseline/inference.py "${args[@]}" --dataset gsm8k \
  --output "$CANARY_WORK/outputs/canary-gsm8k.jsonl"

bash run.sh baseline/inference.py "${args[@]}" --dataset bbh \
  --output "$CANARY_WORK/outputs/canary-bbh.jsonl"

bash run.sh baseline/inference.py "${args[@]}" --dataset humanevalplus \
  --output "$CANARY_WORK/outputs/canary-humanevalplus.jsonl"

bash run.sh baseline/inference.py "${args[@]}" --dataset gpqa \
  --output "$CANARY_WORK/outputs/canary-gpqa-diamond.jsonl"
```

`gpqa` evaluates GPQA Diamond. See [inference details and metrics](INFERENCE.md)
and [baselines](baseline/README.md).

## Train

[`train/`](train/) contains the **Native Margin Three** recipe. Earlier
router training code, SFT and Hugging Face evaluation are in [`archive/`](archive/README.md).
[Shared utilities](tools/canary/) handle data, model pairs and caching.
[Cluster tools](tools/slurm/) handle multi-GPU checks and scheduling.

Use a separate environment. Prepare data with [preprocessing.py](train/preprocessing.py)
and the [Qwen3 0.6B → 8B config](train/configs/qwen3_06b_8b.json). Run the
[two-GPU smoke test](tools/slurm/environment/README.md) and capacity checks
before extracting features with [train.py](train/train.py).

```bash
export CONDA_ENVS_PATH="$CANARY_WORK/envs" CONDA_PKGS_DIRS="$CANARY_WORK/conda-pkgs"
export XDG_CACHE_HOME="$CANARY_WORK/cache" HF_HOME="$CANARY_WORK/cache/huggingface"
export TMPDIR="$CANARY_WORK/tmp"
mkdir -p "$TMPDIR"
conda create -y -n canary-train python=3.12 pip
conda activate canary-train
python -m pip install -r train/requirements.txt
```

Once extraction is complete, normalize features, select hyperparameters on
validation and refit on the training split.

```bash
export STUDY="$CANARY_WORK/qwen3_06b_8b/study"
python train/train.py normalize --study "$STUDY" &&
python train/train.py search --study "$STUDY" &&
python train/train.py final --study "$STUDY"
```

The final router is saved to `$STUDY/final_refit/artifacts/d_head.pt`.
Pass it to `inference.py` with `--checkpoint`.

[code_tests/](code_tests/) contains unit tests, regression tests and smoke checks.
Benchmark inputs stay on the work volume.

[Checkpoints](checkpoints/) · [Evaluation](tools/evaluation.py) · [Baselines](baseline/) · [Archive](archive/) · [Attribution](NOTICE.md)
