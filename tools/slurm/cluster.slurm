#!/bin/bash
set -euo pipefail
root=${1:?}
pair=${2:?}
phase=${3:?}
code=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["code"])' "$root/runtime.json")
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
export HF_HOME=/cluster/work/projects/nn9851k/mht/smolLM_eval_tmp/hf_home
export HF_XET_CACHE="$root/cache/xet" XDG_CACHE_HOME="$root/cache" TMPDIR="$root/tmp"
mkdir -p "$HF_XET_CACHE" "$XDG_CACHE_HOME" "$TMPDIR"
source "$code/tools/slurm/environment/host_tools.sh" "$root"
module --force purge
module load NRIS/GPU
container=/cluster/projects/nn9851k/containers/pytorch2.13_vllm_py3.12_amd_nlpl.sif
if [ "$(uname -m)" = aarch64 ]; then
    container=/cluster/projects/nn9851k/containers/pytorch2.13_vllm_py3.12_arm_nlpl.sif
fi
flags=()
if [ "$phase" != download ] && [ "$phase" != corpus ]; then flags+=(--nv); fi
apptainer exec "${flags[@]}" --bind /cluster:/cluster "$container" python3 -P -u "$code/tools/slurm/cluster.py" "$phase" --root "$root" --pair "$pair"
if [ "$phase" = prepare ]; then
    python3.11 "$code/tools/slurm/cluster.py" schedule --root "$root" --pair "$pair"
elif [ "$phase" = fit ]; then
    python3.11 "$code/tools/slurm/cluster.py" publish --root "$root" --pair "$pair"
fi
