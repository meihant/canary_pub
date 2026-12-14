# Canary

Canary aims to **speed up LLM inference** while preserving answer quality.
A small model proposes each token. A lightweight router calls the large model
when it expects the large model to make a better choice.

The bundled [router](checkpoints/native_three_margin.pt) pairs Qwen3-0.6B
with Qwen3-8B on one NVIDIA GPU. Both language models stay frozen.

## Inference

Run from the repository root on Linux with one NVIDIA GPU. Set `CANARY_WORK`
to a work volume with local model weights and the frozen
[balanced20_v1 release](train/configs/benchmark_default.json).
Set the following storage variables before creating either Conda environment.

```bash
export CANARY_WORK=/path/to/work/canary
export CONDA_ENVS_PATH="$CANARY_WORK/envs" CONDA_PKGS_DIRS="$CANARY_WORK/conda-pkgs"
export XDG_CACHE_HOME="$CANARY_WORK/cache" HF_HOME="$CANARY_WORK/cache/huggingface"
export TMPDIR="$CANARY_WORK/tmp"
mkdir -p "$TMPDIR"

conda create -y -n canary-infer python=3.12 pip
conda activate canary-infer
python -m pip install vllm==0.11.2 transformers==4.57.6
```

Use a fresh [vLLM-Duo v1.4](https://github.com/meihant/vllm-duo/tree/v1.4)
checkout. Link the wheel’s native extensions into the checkout while keeping
the v1.4 Python sources. Use the source requirement for XGrammar (0.1.27)
when pip reports a conflict with the wheel metadata (0.1.25).

```bash
export DUO="$CANARY_WORK/vllm-duo"
GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 --branch v1.4 https://github.com/meihant/vllm-duo.git "$DUO"
python -m pip install -r "$DUO/requirements/common.txt" torch==2.9.0 transformers==4.57.6
cp -asn "$CONDA_PREFIX/lib/python3.12/site-packages/vllm/." "$DUO/vllm/"
```

[inference.py](inference.py) runs Canary with the bundled
[`native_three_margin.pt`](checkpoints/native_three_margin.pt) and
[vLLM-Duo adapter](tools/vllm_duo/) by default. Omit `--router-source` for this setup.

```bash
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
python inference.py --runtime "$DUO" \
  --small-model "$CANARY_WORK/models/Qwen3-0.6B" \
  --large-model "$CANARY_WORK/models/Qwen3-8B" \
  --benchmark-root "$CANARY_WORK/benchmarks/balanced20_v1/development" \
  --dataset gsm8k --output "$CANARY_WORK/outputs/canary-gsm8k.jsonl"
```

For a pure LLM run, use [baseline/inference.py](baseline/README.md) with
`--router llm`, the same settings and a different output file.
Compare elapsed time and accuracy on the same questions.

See [grading requirements](INFERENCE.md) for math, IFEval and code tasks.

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
