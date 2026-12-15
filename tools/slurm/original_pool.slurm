#!/bin/bash
set -euo pipefail
root=${1:?study root}
pair=${2:?model pair}
run=${3:?published launcher root}
phase=${4:?phase}
launch="$run/repository/tools/slurm"
study="$root/$pair/study"
frozen=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["code"])' "$root/runtime.json")
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
export HF_HOME=/cluster/work/projects/nn9851k/mht/smolLM_eval_tmp/hf_home
export HF_XET_CACHE="$root/cache/xet" XDG_CACHE_HOME="$root/cache" TMPDIR="$root/tmp"
mkdir -p "$HF_XET_CACHE" "$XDG_CACHE_HOME" "$TMPDIR"
if [ "$phase" = publish ]; then
    exec python3.11 "$launch/cluster.py" publish --root "$root" --pair "$pair"
fi
module --force purge
module load NRIS/GPU
if [ "$phase" = normalize ] && [ "$pair" = qwen3_06b_32b ]; then
    cpu_image=/cluster/projects/nn9851k/containers/pytorch2.13_vllm_py3.12_amd_nlpl.sif
    if [ "$(uname -m)" = aarch64 ]; then
        cpu_image=/cluster/projects/nn9851k/containers/pytorch2.13_vllm_py3.12_arm_nlpl.sif
    fi
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    exec apptainer exec --bind /cluster:/cluster "$cpu_image" python3 -P -u "$launch/shared_normalization.py" "$root"
fi
container=/cluster/projects/nn9851k/containers/pytorch2.13_vllm_py3.12_arm_nlpl.sif
gpu=(apptainer exec --nv --bind /cluster:/cluster "$container" python3 -P -u)
trainer=("${gpu[@]}" "$frozen/train/train.py")
case "$phase" in
    teacher)
        "${gpu[@]}" "$launch/original_pool.py" check "$root" "$pair" "$run"
        python3.11 "$launch/original_pool.py" handoff "$root" "$pair" "$run"
        # A batch-only signal interrupts wait. Requeue the same job ID so
        # afterok dependencies remain intact and the original queue can resume.
        requeue_teacher() {
            if [ ! -f "$study/queue_teacher/passed.json" ]; then
                echo "Allocation near wall time. Requeueing $SLURM_JOB_ID with saved labels."
                scontrol requeue "$SLURM_JOB_ID"
            fi
        }
        trap requeue_teacher USR1
        "${gpu[@]}" "$frozen/train/feature_pool.py" --study "$study" --mode teacher --workers 4 &
        pool_pid=$!
        wait "$pool_pid" || {
            rc=$?
            if [ "$rc" -eq 138 ]; then wait "$pool_pid"; else exit "$rc"; fi
        }
        trap - USR1
        ;;
    normalize)
        "${trainer[@]}" normalize --study "$study"
        ;;
    trial)
        "${trainer[@]}" train --study "$study" --index "$SLURM_ARRAY_TASK_ID"
        ;;
    final)
        # Completed LR trials are reused by the original search entrypoint.
        "${trainer[@]}" search --study "$study" --search-workers 1
        "${trainer[@]}" final --study "$study"
        "${gpu[@]}" "$launch/original_pool.py" verify-final "$root" "$pair" "$run"
        ;;
    *) exit 2 ;;
esac
