#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/container_env.sh"
if [[ ! -f "$SIF" || ! -f "$VENV/bin/activate" || ! -e "$DUO/vllm_dual/__init__.py" ]]; then
    echo "Run bash install_container.sh on the target architecture first." >&2
    exit 1
fi
export APPTAINERENV_PYTHONPATH="$DUO:$REPO"
if [[ -n ${SLURM_ARRAY_TASK_ID:-} ]]; then export APPTAINERENV_SLURM_ARRAY_TASK_ID="$SLURM_ARRAY_TASK_ID"; fi
if [[ -n ${GSM8K_OUTPUT:-} ]]; then export APPTAINERENV_GSM8K_OUTPUT="$GSM8K_OUTPUT"; fi
export APPTAINERENV_VLLM_ENABLE_V1_MULTIPROCESSING=0 APPTAINERENV_VLLM_ATTENTION_BACKEND=FLASH_ATTN
export APPTAINERENV_VLLM_NO_USAGE_STATS=1 APPTAINERENV_HF_HUB_OFFLINE=1
export APPTAINERENV_TOKENIZERS_PARALLELISM=false APPTAINERENV_OMP_NUM_THREADS=6
export APPTAINERENV_TRITON_CACHE_DIR="$WORK/cache/triton" APPTAINERENV_CUDA_CACHE_PATH="$WORK/cache/cuda"
# HumanEval+ grades generated code only inside the existing bubblewrap sandbox.
for arg in "$@"; do
    if [[ "$arg" == humanevalplus || "$arg" == --dataset=humanevalplus ]]; then
        source "$REPO/tools/slurm/environment/host_tools.sh" "$WORK"
        break
    fi
done
exec apptainer exec --nv "${BIND[@]}" "$SIF" bash -c '
    source "$1/bin/activate" || exit 1
    shift
    exec python -u "$@"
' bash "$VENV" "$@"
