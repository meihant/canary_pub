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
if [[ $(git -C "$DUO" rev-parse HEAD) != "$REVISION" ]]; then
    if ! git -C "$DUO" diff --quiet HEAD -- || [[ $(git -C "$DUO" remote get-url origin) != https://github.com/meihant/vllm-duo.git ]]; then
        echo "Preserve local edits and install the pinned Duo revision $REVISION in $DUO." >&2
        exit 1
    fi
    git -C "$DUO" cat-file -e "$REVISION^{commit}" 2>/dev/null ||
        git -C "$DUO" fetch --depth 1 --filter=blob:none origin "$REVISION"
    git -C "$DUO" checkout --detach "$REVISION"
fi
test -s "$DUO/vllm_dual/routers.py"
if [[ ! -f "$WORK/wheels/suffix-v1-$ARCH.ready" ]]; then
    bash "$REPO/tools/canary/prepare_wheels.sh"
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

site_dir=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
if [[ ! -f "$site_dir/arctic_inference/.suffix-0.1.1" ]] ||
    ! python -c 'from arctic_inference.suffix_decoding import SuffixDecodingCache' 2>/dev/null; then
    bash tools/canary/build_suffix.sh "$CANARY_WORK/wheels" "$site_dir"
    touch "$site_dir/arctic_inference/.suffix-0.1.1"
fi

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
from arctic_inference.suffix_decoding import SuffixDecodingCache
from vllm_dual.config import DualModelConfig
from vllm_dual.token_routers import RandomRouter, ForceSLMRouter, ForceLLMRouter
from tools.vllm_duo.router import load_router
cfg = DualModelConfig(enabled=True, mode="lazy", sync_forward_enabled=True,
                      queue_large=True, router_type="entropy")
assert (cfg.queued_flush_positions, cfg.queued_wait_rounds) == (256, 4)
assert all((cfg.incremental_penalty, cfg.incremental_blocks, cfg.reuse_packed_history,
            cfg.compact_steps, cfg.overlap_sampling))
root = Path(os.environ["CANARY_WORK"]) / "vllm-duo"
for module in (vllm, vllm_dual):
    assert Path(module.__file__).resolve().is_relative_to(root), module.__file__
assert vllm.__version__.split("+")[0] == "0.12.0", vllm.__version__
print({p: metadata.version(p) for p in ("vllm", "torch", "transformers", "xgrammar")})
PY
CONTAINER
