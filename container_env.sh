# Sourced by install_container.sh and run.sh.
REPO=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
: "${CANARY_WORK:?Set CANARY_WORK to a shared work directory}"
mkdir -p "$CANARY_WORK"
WORK=$(cd -- "$CANARY_WORK" && pwd -P)
case "${CANARY_ARCH:-$(uname -m)}" in
    aarch64|arm64) ARCH=arm64 ;;
    x86_64|amd64) ARCH=amd64 ;;
    *) echo "Unsupported architecture" >&2; exit 1 ;;
esac

VERSION=0.12.0
REVISION=e3bfb655f9e1291ac7f72611790dbfab0b97399e
SIF="$WORK/images/vllm-$VERSION-$ARCH.sif"
VENV="$WORK/envs/inference-$VERSION-$ARCH"
DUO="$WORK/vllm-duo"
export APPTAINER_CACHEDIR="$WORK/cache/apptainer" APPTAINER_TMPDIR="${APPTAINER_TMPDIR:-/tmp}"
export APPTAINERENV_CANARY_WORK="$WORK" APPTAINERENV_PYTHONNOUSERSITE=1
export APPTAINERENV_XDG_CACHE_HOME="$WORK/cache" APPTAINERENV_HF_HOME="$WORK/cache/huggingface"
export APPTAINERENV_PYTHONDONTWRITEBYTECODE=1
unset APPTAINERENV_PYTHONPATH
BIND=(--cleanenv --bind "$WORK:$WORK" --bind "$REPO:$REPO" --pwd "$REPO")
