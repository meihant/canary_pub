#!/bin/bash
#SBATCH --job-name=canary-router-classify
#SBATCH --account=nn9851k
#SBATCH --partition=accel
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=80G
#SBATCH --time=1-00:00:00
#SBATCH --output=/cluster/work/projects/nn9851k/mht/end2end_eval_20261119/router_comparison_20261120/job-%j.out
#SBATCH --error=/cluster/work/projects/nn9851k/mht/end2end_eval_20261119/router_comparison_20261120/job-%j.err
set -euo pipefail
module --force purge
module load NRIS/GPU
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
cd /cluster/work/projects/nn9851k/mht/end2end_eval_20261119
exec python3 -u router_comparison_20261120/launch.py
