#!/usr/bin/env bash
# Run on the download host for the GPU host's architecture.
set -euo pipefail
source "$(dirname -- "$0")/../../container_env.sh"
mkdir -p "$WORK/wheels"
case "$ARCH" in
    arm64) platform=aarch64 ;;
    amd64) platform=x86_64 ;;
esac
python_bin=${PYTHON:-$(command -v python3.11 || command -v python3)}
"$python_bin" -m pip download --no-deps --only-binary=:all: --python-version 3.12 \
    --platform "manylinux_2_28_$platform" --platform "manylinux_2_17_$platform" \
    --platform "manylinux2014_$platform" --dest "$WORK/wheels" \
    -r "$REPO/requirement_inference.txt" cmake==3.31.6 ninja==1.11.1.4 nanobind==2.9.2
"$python_bin" - "$WORK/wheels" <<'PY'
import hashlib
from pathlib import Path
import sys
import urllib.request

path = Path(sys.argv[1]) / "arctic_inference-0.1.1.tar.gz"
url = "https://files.pythonhosted.org/packages/source/a/arctic-inference/arctic_inference-0.1.1.tar.gz"
if not path.is_file():
    urllib.request.urlretrieve(url, path.with_suffix(".partial"))
    path.with_suffix(".partial").replace(path)
if hashlib.sha256(path.read_bytes()).hexdigest() != "36857e2fbe3ead34821a04be98dfab95086050c1e38199c8fdfe308234fdcf63":
    raise ValueError("Arctic Inference source hash mismatch")
PY
touch "$WORK/wheels/suffix-v1-$ARCH.ready"
