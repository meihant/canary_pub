#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/container_env.sh"
case "${1:-}" in
    ""|--prepare-only) ;;
    *) echo "Usage: bash install_container.sh [--prepare-only]" >&2; exit 2 ;;
esac

mkdir -p "$WORK"/{images,envs,wheels,cache/apptainer} "$APPTAINER_TMPDIR"
# Fetch just the two runtime packages. Keep large experiment artifacts out.
if [[ ! -e "$DUO" ]]; then
    staging=$(mktemp -d "$WORK/duo.XXXXXXXX")
    git init -q "$staging"
    git -C "$staging" remote add origin https://github.com/meihant/vllm-duo.git
    git -C "$staging" sparse-checkout set --no-cone '/vllm/' '/vllm_dual/'
    git -C "$staging" fetch --depth 1 --filter=blob:none origin "$REVISION"
    git -C "$staging" checkout --detach "$REVISION"
    mv -T "$staging" "$DUO"
fi
if [[ $(git -C "$DUO" rev-parse HEAD) != "$REVISION" || ! -f "$DUO/vllm_dual/__init__.py" ]]; then
    echo "Expected vLLM-Duo $REVISION at $DUO. Use a fresh CANARY_WORK." >&2
    exit 1
fi
if [[ ! -f "$WORK/wheels/transformers-4.57.6-py3-none-any.whl" ]]; then
    "${PYTHON:-python3}" -m pip download --no-deps --only-binary=:all: --python-version 3.12 \
        -r "$REPO/requirement_inference.txt" -d "$WORK/wheels"
fi
if [[ ! -e "$SIF" ]]; then
    apptainer build --arch "$ARCH" --mksquashfs-args "-processors 4" "$SIF" "docker://vllm/vllm-openai:v$VERSION"
fi
apptainer sif list "$SIF" | grep -F "System/$ARCH)" >/dev/null
echo "Image ready: $SIF"
if [[ ${1:-} == --prepare-only ]]; then exit 0; fi

# This part runs on the target architecture, with no network access required.
apptainer exec "${BIND[@]}" "$SIF" bash -seu -- "$VENV" "$DUO" <<'CONTAINER'
if [[ ! -f "$1/pyvenv.cfg" ]]; then
    python3.12 -m venv --system-site-packages "$1"
fi
# Older venvs point at /usr/bin/python3 via /etc/alternatives, outside the grading sandbox.
if [[ -L "$1/bin/python3" && $(readlink "$1/bin/python3") == /usr/bin/python3 ]]; then
    ln -sfn "$(readlink -f /usr/bin/python3)" "$1/bin/python3"
fi
source "$1/bin/activate"
python -m pip install --no-index --find-links "$CANARY_WORK/wheels" -r requirement_inference.txt

# Keep Duo's Python code and supply missing compiled modules and generated files.
base=$(python -c 'from importlib.metadata import distribution; print(distribution("vllm").locate_file("vllm"))')
for src in "$base"/*.so "$base"/{_version.py,vllm_flash_attn,third_party/triton_kernels}; do
    dest="$2/vllm/${src#"$base/"}"
    if [[ ! "$src" -ef "$dest" ]]; then
        ln -sT "$src" "$dest"
    fi
done
test -f "$2/vllm/_C.abi3.so"
PYTHONPATH="$2" python - <<'PY'
import importlib.metadata as metadata
from pathlib import Path
import os
import vllm, vllm_dual
root = Path(os.environ["CANARY_WORK"]) / "vllm-duo"
for module in (vllm, vllm_dual):
    assert Path(module.__file__).resolve().is_relative_to(root), module.__file__
assert vllm.__version__.split("+")[0] == "0.12.0", vllm.__version__
print({p: metadata.version(p) for p in ("vllm", "torch", "transformers", "xgrammar")})
PY
CONTAINER
