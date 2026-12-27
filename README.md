# Canary

Canary aims to **speed up LLM inference** while preserving answer quality.
A small model proposes each token. A lightweight router calls the large model
when it expects the large model to make a better choice.

The bundled [router](checkpoints/native_three_margin.pt) pairs Qwen3-0.6B
with Qwen3-8B on one NVIDIA GPU. Both language models stay frozen.

## Inference

Run from the repository root with Bash, Git, Apptainer and one NVIDIA GPU.
Use a shared work directory visible at the same absolute path on both hosts.

### Prepare the environment

[install_container.sh](install_container.sh) builds an Apptainer image from
[`vllm/vllm-openai:v0.12.0`](https://hub.docker.com/r/vllm/vllm-openai/tags?name=v0.12.0).
It pairs the image's native extensions with [vLLM-Duo v1.4 at 1b29066](https://github.com/meihant/vllm-duo/commit/1b29066699eda5e63bf392a05fec86d7092e8af1)
and installs Transformers 4.57.6 in a Python 3.12 virtual environment that
inherits Torch 2.9.0 and XGrammar 0.1.27 from the image.

On a networked machine with the target architecture, run the installer once.
The host needs Python with pip for the initial wheel download.

```bash
export CANARY_WORK=/path/to/work/canary
bash install_container.sh
```

On a cluster with an x86 login node and offline ARM64 GPU nodes, use these
two steps instead. Export the same `CANARY_WORK` on both nodes. The build
uses `/tmp` for unpacking unless you set `APPTAINER_TMPDIR`.

```bash
# Login node
CANARY_ARCH=arm64 PYTHON=python3.11 bash install_container.sh --prepare-only

# Inside the ARM64 GPU allocation
bash install_container.sh
```

### GSM8K with the Canary router

Use the frozen [balanced20_v1](train/configs/benchmark_default.json) release.
The benchmark directory must contain `release.json`, `tasks/gsm8k/validation.jsonl`
and `tasks/gsm8k/test.jsonl`. The loader checks the hashes and counts before
applying any test limit. The installer does not download benchmark data.

If the model directories are missing, download both checkpoints on a networked
host with the Hugging Face CLI.

```bash
export HF_HOME="$CANARY_WORK/cache/huggingface"
hf download Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca \
  --local-dir "$CANARY_WORK/models/Qwen3-0.6B"
hf download Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 \
  --local-dir "$CANARY_WORK/models/Qwen3-8B"
```

On one GPU, [inference.py](inference.py) uses the bundled
[Canary checkpoint](checkpoints/native_three_margin.pt) and [Duo adapter](tools/vllm_duo/).
The following settings use 16 concurrent requests, an 8,192-token context
and a shared KV cache budget calculated from the device and both BF16 models.
Each run warms up on 16 validation questions before timing the test questions.

```bash
args=(
  --runtime "$CANARY_WORK/vllm-duo"
  --small-model "$CANARY_WORK/models/Qwen3-0.6B"
  --large-model "$CANARY_WORK/models/Qwen3-8B"
  --benchmark-root "$CANARY_WORK/benchmarks/balanced20_v1/development"
  --dataset gsm8k --router canary --threshold 0.2
  --max-num-seqs 16 --max-num-batched-tokens 32768
  --max-cudagraph-capture-size 1024
  --queued-flush-positions 256 --queued-wait-rounds 4
)

# Check routing, generation and grading on four test questions.
bash run.sh inference.py "${args[@]}" --limit 4 \
  --output "$CANARY_WORK/outputs/gsm8k-check.jsonl"
```

After the check succeeds, run all 1,319 test questions in the same shell.

```bash
bash run.sh inference.py "${args[@]}" \
  --output "$CANARY_WORK/outputs/canary-gsm8k.jsonl"
```

For validation warm-up alone, replace `--limit 4` with `--smoke`. This skips
test generation and grading. The ARM64 GH200 check covered warm-up and four
graded questions with the settings above.

Each graded run saves predictions at `--output` and appends `.grades.jsonl`,
`.summary.json` and `.summary.csv` to that path. Look for `grading_complete=true`
and inspect `accuracy`, `output_tokens_per_second`, `large_token_ratio` and
`gpu_memory_peak_gib`. Use a new output name to preserve previous runs.

See [INFERENCE.md](INFERENCE.md) for metrics and other grading dependencies,
and [baseline/inference.py](baseline/README.md) for pure models and other routers.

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
