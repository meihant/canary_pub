#!/usr/bin/env bash
# Build only the CPU suffix tree used by vLLM 0.12 in the target container.
set -euo pipefail
wheels=$1
dest=$2
archive="$wheels/arctic_inference-0.1.1.tar.gz"
echo "36857e2fbe3ead34821a04be98dfab95086050c1e38199c8fdfe308234fdcf63  $archive" | sha256sum -c -
temp=$(mktemp -d)
trap 'rm -rf "$temp"' EXIT
tar -xzf "$archive" -C "$temp" --strip-components=1
python -m pip install --no-index --no-deps --target "$temp/deps" nanobind==2.9.2 cmake==3.31.6 ninja==1.11.1.4 --find-links "$wheels"
export PYTHONPATH="$temp/deps:${PYTHONPATH:-}"
export PATH="$temp/deps/bin:$PATH"
cmake -G Ninja -S "$temp/csrc/suffix_decoding" -B "$temp/build" -DPython_EXECUTABLE="$(command -v python)" -DCMAKE_BUILD_TYPE=Release
cmake --build "$temp/build" --parallel 4
pkg="$dest/arctic_inference"
mkdir -p "$pkg/suffix_decoding"
cp "$temp/arctic_inference/__init__.py" "$temp/LICENSE" "$pkg/"
cp "$temp"/arctic_inference/suffix_decoding/{__init__,cache}.py "$temp"/build/_C*.so "$pkg/suffix_decoding/"
PYTHONPATH="$dest:$PYTHONPATH" python -c 'from arctic_inference.suffix_decoding import SuffixDecodingCache'
