#!/bin/bash
set -euo pipefail
code=${1:?published code}
study=${2:?frozen study}
frozen=${3:?frozen code}
receipt=${4:?GPU gate receipt}
mode=${5:?benchmark or run}
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
export HF_HOME=/cluster/work/projects/nn9851k/mht/smolLM_eval_tmp/hf_home
export XDG_CACHE_HOME="$(dirname "$receipt")/cache" TMPDIR="$(dirname "$receipt")/tmp"
mkdir -p "$XDG_CACHE_HOME" "$TMPDIR"
module --force purge
module load NRIS/GPU
container=/cluster/projects/nn9851k/containers/pytorch2.13_vllm_py3.12_arm_nlpl.sif
args=()
if [ "$mode" = benchmark ]; then args+=(--benchmark); elif [ "$mode" != run ]; then exit 2; fi
apptainer exec --nv --bind /cluster:/cluster "$container" python3 -P -u "$code/tools/slurm/teacher_speed.py" --study "$study" --frozen-code "$frozen" --receipt "$receipt" "${args[@]}"
