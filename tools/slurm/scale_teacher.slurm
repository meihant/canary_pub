#!/bin/bash
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=16
#SBATCH --mem=384G
#SBATCH --time=7-00:00:00
set -euo pipefail
code=${1:?published code}
study=${2:?study}
frozen=${3:?frozen code}
receipt=${4:?benchmark path}
old=${5:?old teacher}
fit=${6:?fit job}
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
export HF_HOME=/cluster/work/projects/nn9851k/mht/smolLM_eval_tmp/hf_home
export XDG_CACHE_HOME="$(dirname "$code")/cache" TMPDIR="$(dirname "$code")/tmp/$SLURM_JOB_ID"
mkdir -p "$XDG_CACHE_HOME" "$TMPDIR"
module --force purge
module load NRIS/GPU
container=/cluster/projects/nn9851k/containers/pytorch2.13_vllm_py3.12_arm_nlpl.sif
entry="$code/tools/slurm/scale_teacher.py"
args=(--study "$study" --frozen-code "$frozen" --receipt "$receipt" --old "$old" --fit "$fit")
gpu=(apptainer exec --nv --bind /cluster:/cluster "$container" python3 -P -u "$entry")
"${gpu[@]}" check "${args[@]}"
python3.11 "$entry" handoff "${args[@]}"
apptainer exec --nv --bind /cluster:/cluster "$container" python3 -P -u "$code/tools/slurm/teacher_speed.py" --study "$study" --frozen-code "$frozen" --receipt "$receipt" --workers 4
