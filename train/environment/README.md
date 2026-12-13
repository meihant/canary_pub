# Training environment

Use one node with two GPUs (`sbatch --nodes=1 --gpus-per-node=2`).
GPU-tested on 2 × NVIDIA GH200 120GB (aarch64): Python 3.12.3,
PyTorch **2.13.0a0+8145d630e8.nv26.06**, CUDA 13.3, Triton
3.6.0+git5d72932fc5.nv26.3, Transformers 5.6.2, NumPy 2.2.2,
PyArrow 26.0.0, huggingface-hub 1.33.0, safetensors 0.8.0.
The two-device regression reproduced the original failure and passed after the
CUDA-device guard, with exactly matching features/margins and restored caller device.

## Minimal Conda setup

```bash
conda create -n canary-train python=3.12.3 pip -y
conda activate canary-train
# Supply a CUDA-enabled PyTorch wheel for your architecture and driver.
python -m pip install "${TORCH_WHEEL:?Set TORCH_WHEEL to your CUDA PyTorch wheel}"
python -m pip install transformers==5.6.2 numpy==2.2.2 pyarrow==26.0.0 huggingface_hub==1.33.0 safetensors==0.8.0
export HF_HOME=/path/to/work/cache/huggingface
export XDG_CACHE_HOME=/path/to/work/cache
python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.device_count() >= 2; print(torch.__version__, torch.version.cuda)'
python train/smoke.py --config /path/to/work/model_config.json --work /path/to/work/fresh-smoke
```

The tested NVIDIA development build is not equivalent to `pip install torch==2.13.0`.
The Conda recipe has not itself been GPU-qualified; a different wheel/environment
must pass the public smoke before full training. The verified Olivia image is
`/cluster/projects/nn9851k/containers/pytorch2.13_vllm_py3.12_arm_nlpl.sif`
with `apptainer exec --nv --bind /cluster:/cluster`. Keep all data/cache/output on work.


For LiveCodeBench, the NVIDIA container may omit `bwrap` even when Olivia has it.
`host_tools.sh` copies the host's native-architecture bubblewrap binary to the run's
work directory, records its SHA256, and prepends that directory inside Apptainer.
Existing different binaries are rejected. Both diagnostic and final evaluation
must pass an actual isolated Python/NumPy/psutil/tqdm import preflight. Missing
libraries or disabled user namespaces remain hard errors; there is no unsandboxed
code-execution fallback. No root installation or downloaded executable is needed
when the host already provides bubblewrap.

Apptainer can mark its root mount `unbindable`, causing bubblewrap to fail on
`--ro-bind /usr /usr` with `Invalid argument`. The launcher installs `bwrap.sh`
ahead of the host binary: it opens a fresh user and mount namespace, makes mount
propagation private there, then invokes the unchanged native bubblewrap binary.
The parent container and host mounts remain unchanged. Bubblewrap still removes
network access and exposes only the explicit grading mounts; no unsandboxed
fallback is used. `unshare` and `mount` from util-linux are required.
