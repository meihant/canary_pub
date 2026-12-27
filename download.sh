#!/usr/bin/env bash
set -euo pipefail
: "${CANARY_WORK:?Set CANARY_WORK to a work directory outside the repository}"
mkdir -p "$CANARY_WORK"
CANARY_WORK=$(realpath "$CANARY_WORK")
cd "$(dirname -- "$0")"
mkdir -p "$CANARY_WORK"/{cache,models,envs}
export HF_HOME="$CANARY_WORK/cache/huggingface"
export PIP_CACHE_DIR="$CANARY_WORK/cache/pip"

# The download host can have a different CPU architecture from the GPU host.
env_dir="$CANARY_WORK/envs/download-$(uname -m)"
if [[ ! -f "$env_dir/bin/activate" ]]; then
    "${PYTHON:-$(command -v python3.11 || command -v python3)}" -m venv "$env_dir"
fi
source "$env_dir/bin/activate"
if [[ ! -x "$env_dir/bin/hf" ]] || ! python -c 'import pyarrow' 2>/dev/null; then
    python -m pip install "huggingface-hub==0.36.0" "pyarrow==21.0.0"
fi
python train/preprocessing.py inference-data --work "$CANARY_WORK/benchmarks/balanced20_v1"

# Reuse local snapshots linked into the work directory without writing through them.
download_model() {
    local name=$1 revision=$2 path="$CANARY_WORK/models/$1"
    if [[ ! -L "$path" ]]; then
        hf download "Qwen/$name" --revision "$revision" --local-dir "$path"
    fi
    echo "Verifying $name"
    (cd "$path" && sha256sum --quiet -c -) < "train/configs/$name.sha256"
}
download_model Qwen3-0.6B c1899de289a04d12100db370d81485cdf75e47ca
download_model Qwen3-8B b968826d9c46dd6066d109eabc6255188de91218
