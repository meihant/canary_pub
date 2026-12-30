#!/usr/bin/env bash
set -euo pipefail
: "${CANARY_WORK:?Set CANARY_WORK to a work directory outside the repository}"
pairs=" ${SWEEP_PAIRS:-qwen8 qwen32 gemma27} "
for pair in $pairs; do
    case "$pair" in
        qwen8|qwen32|gemma27) ;;
        *) echo "Unknown pair $pair" >&2; exit 2 ;;
    esac
done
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
python baseline/validation200.py --work "$CANARY_WORK/benchmarks/balanced20_v1"
PYTHON=python bash tools/canary/prepare_wheels.sh

# Accept local snapshots, including links into an existing shared model cache.
model() {
    local repo=$1 revision=$2 path=${3:-"$CANARY_WORK/models/${1##*/}"}
    if [[ ! -L "$path" ]]; then
        hf download "$repo" --revision "$revision" --local-dir "$path" \
            --include '*.json' '*.safetensors' '*.model' '*.txt' '*.jinja'
    fi
    python - "$path" "$repo" <<'PY'
import json
import sys
from pathlib import Path
p = Path(sys.argv[1])
if not sys.argv[2].endswith(".eagle3"):
    for name in ("tokenizer.json", "tokenizer_config.json"):
        json.loads((p / name).read_text())
json.loads((p / "config.json").read_text())
index = p / "model.safetensors.index.json"
files = set(json.loads(index.read_text())["weight_map"].values()) if index.is_file() else {"model.safetensors"}
for name in files:
    if (p / name).stat().st_size < 1024:
        raise ValueError(f"Missing weights at {p/name}")
PY
    if [[ -f "train/configs/${repo##*/}.sha256" ]]; then
        (cd "$path" && sha256sum --quiet -c -) < "train/configs/${repo##*/}.sha256"
    fi
    case "$repo" in
        RedHatAI/Qwen3-8B-*) echo "ca1fa9bba3eaa6a42848d6f7aede55ec0cc3a72e23381ee58afb8d594917a69a  $path/model.safetensors" | sha256sum -c - ;;
        RedHatAI/Qwen3-32B-*) echo "e6343761b2ca1ac528c6eb09b13f1e1f880b8a2cde20c5f42105338f15ed26b8  $path/model.safetensors" | sha256sum -c - ;;
        nics-efc/CoLLM_*)
            python -c 'import json
for name, digest in json.load(open("checkpoints/baselines.json"))["co_llm_files"].items():
    print(digest, name, sep="  ")' | (cd "$path" && sha256sum --quiet -c -) ;;
    esac
}

router_head() {
    local repo=$1 version=$2 file=$3 dst=$4 sha=$5
    mkdir -p "$(dirname "$dst")"
    if [[ ! -s "$dst" ]]; then
        local cached
        cached=$(hf download "$repo" "$file" --revision "$version")
        cp "$cached" "$dst.partial"
        echo "$sha  $dst.partial" | sha256sum -c -
        mv "$dst.partial" "$dst"
    fi
    echo "$sha  $dst" | sha256sum -c -
}

r2r=nics-efc/R2R_router_collections
revision=a5bbf390c9811f68dcf71150175c3034b7a6ba97
if [[ "$pairs" == *" qwen8 "* || "$pairs" == *" qwen32 "* ]]; then
    model Qwen/Qwen3-0.6B c1899de289a04d12100db370d81485cdf75e47ca
fi
if [[ "$pairs" == *" qwen8 "* ]]; then
    model Qwen/Qwen3-8B b968826d9c46dd6066d109eabc6255188de91218
    model RedHatAI/Qwen3-8B-speculator.eagle3 1bd6def50bb39f63760358017b4ce070929a5fb7
    router_head "$r2r" "$revision" 'Qwen3-0.6B+Qwen3-8B/default_router.pt' \
        "${BASELINE_ASSETS:-$CANARY_WORK/baseline_assets/gsm8k_06b_8b}/r2r/default_router.pt" \
        6af4449568f46693954bde71d591dafe2d6a2f48e16fd825799a2655bc48aa09
fi
if [[ "$pairs" == *" qwen32 "* ]]; then
    model Qwen/Qwen3-32B 9216db5781bf21249d130ec9da846c4624c16137
    model RedHatAI/Qwen3-32B-speculator.eagle3 9279c919c214d1187e01490d70786b1aea32f0b2
    assets="$CANARY_WORK/baseline_assets/gsm8k_06b_32b"
    model nics-efc/CoLLM_Qwen3_0_6B 68800c978075da174098c45683dfe4fab936ee2c "$assets/collm/CoLLM_Qwen3_0_6B"
    router_head "$r2r" "$revision" 'Qwen3-0.6B+Qwen3-32B/default_router.pt' \
        "$assets/r2r/default_router.pt" cf1c1cf2031182fc4f1d63aa768eb898a4ef68bced6f35428ed865ee2b3e37e2
    router_head nics-efc/CITER_Qwen3_0_6B_Qwen3_32B e9575a67afaeae39d134bd4ae10ffa2b26e78da1 \
        confidence_model.pth "$assets/citer/confidence_model.pth" f5fa3efea741778bd8fa89f23ec0022c86077b06d5af5e8729bb39acce92275a
fi
if [[ "$pairs" == *" gemma27 "* ]]; then
    model google/gemma-3-1b-it dcc83ea841ab6100d6b47a070329e1ba4cf78752
    model google/gemma-3-27b-it 005ad3404e59d6023443cb575daa05336842228a
fi

# Sparse or older checkouts may predate a publication. Fetch only missing
# files from one GitHub revision and verify the paired receipt before use.
python - $pairs <<'PY'
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

names = {"qwen8": "0.6_8B", "qwen32": "0.6_32B", "gemma27": "gemma3_1b_27b"}
repo = "https://github.com/meihant/canary_pub.git"
with TemporaryDirectory() as tmp:
    src = Path(tmp) / "source"
    for pair in sys.argv[1:]:
        stem = "checkpoints/native_margin_three_" + names[pair]
        weights, receipt = (Path(stem + ext) for ext in (".pt", ".json"))
        data = {}
        for file in (receipt, weights):
            if file.is_file():
                data[file] = file.read_bytes()
                continue
            if not src.exists():
                subprocess.run(["git", "clone", "--depth=1", "--filter=blob:none",
                                "--branch=main", "--no-checkout", repo, src], check=True)
            result = subprocess.run(["git", "-C", src, "show", f"HEAD:{file}"], capture_output=True)
            if result.returncode:
                sys.exit(f"Unable to fetch {file} from canary_pub/main. Check access and publication.\n{result.stderr.decode()}")
            data[file] = result.stdout
        if hashlib.sha256(data[weights]).hexdigest() != json.loads(data[receipt])["checkpoint_sha256"]:
            sys.exit(f"Checkpoint hash mismatch for {weights}. Check the local file and receipt.")
        for file, blob in data.items():
            if not file.exists():
                file.parent.mkdir(exist_ok=True)
                with file.open("xb") as stream:
                    stream.write(blob)
        print("Verified", weights, flush=True)
PY
