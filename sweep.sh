#!/usr/bin/env bash
set -euo pipefail

python_bin=${SWEEP_PYTHON:-python3}
if [[ -z ${SWEEP_PYTHON:-} ]] && command -v python3.11 >/dev/null; then
    python_bin=python3.11
fi

# The fixed GSM8K comparison uses the same public inference CLI as the grid.
if [[ ${1:-} == fixed ]]; then
    cd "$(dirname -- "$0")"
    shift
    case "${1:-}" in
        run|smoke) exec bash run.sh gsm8k_b16.py "$@" ;;
        plan|check|submit|report) exec "$python_bin" gsm8k_b16.py "$@" ;;
        *) echo "Usage: bash sweep.sh fixed {plan|check|smoke|submit|run|report} [method] [--max-num-seqs N]" >&2; exit 2 ;;
    esac
fi

# bash sweep.sh run submits the missing cells on Fox. Use plan or report offline.
datasets=(gsm8k bbh humanevalplus gpqa)
read -ra pairs <<< "${SWEEP_PAIRS:-qwen32}"
thresholds=(0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9)
repeats=1
max_parallel=20
max_num_seq=${MAX_NUM_SEQS:-32}
capture_size=1024
bbh_time=${SWEEP_TIME:-24:00:00}
other_time=${SWEEP_TIME:-12:00:00}
validation_repeats=1
# A single draft length goes straight to test. Multiple lengths enable validation.
eagle_tokens=(3)
suffix_tokens=(24)
# The selected concurrency follows the array workers via sbatch --export=ALL.
case "${2:-}" in
    --max-num-seqs|--max-num-seq|--max_num_seq|--max_num_seqs)
        max_num_seq=${3:-}
        [[ $# == 3 ]] || { echo "Expected one batch size" >&2; exit 2; }
        ;;
    "") ;;
    *) [[ -n ${SLURM_ARRAY_TASK_ID:-} && $1 == run && $# == 2 ]] ||
        { echo "Unknown option $2" >&2; exit 2; } ;;
esac
if [[ ! $max_num_seq =~ ^[1-9][0-9]{0,4}$ ]] || (( max_num_seq > 32768 )); then
    echo "max_num_seqs must be an integer from 1 to 32768" >&2
    exit 2
fi
export MAX_NUM_SEQS="$max_num_seq"
export CANARY_WORK="${CANARY_WORK:-/cluster/work/projects/ec403/canary-inference}"
work="$CANARY_WORK"
benchmark="${CANARY_BENCHMARK_ROOT:-$work/benchmarks/balanced20_v1/development}"
output="${SWEEP_DIR:-$work/outputs/sweep_32k_shared}"
# Preserve existing B16 runs. Other sizes have independent validation and test results.
if (( max_num_seq != 16 )); then output="$output/b$max_num_seq"; fi
declare -A methods small_models large_models weights router_source
methods[qwen8]="llm slm canary r2r suffix eagle3"
small_models[qwen8]="$work/models/Qwen3-0.6B"
large_models[qwen8]="$work/models/Qwen3-8B"
weights[qwen8,canary]="checkpoints/native_margin_three_0.6_8B.pt"
weights[qwen8,r2r]="${BASELINE_ASSETS:-$work/baseline_assets/gsm8k_06b_8b}/r2r/default_router.pt"
weights[qwen8,eagle3]="$work/models/Qwen3-8B-speculator.eagle3"

methods[qwen32]="canary citer collm r2r eagle3 suffix"
small_models[qwen32]="$work/models/Qwen3-0.6B"
large_models[qwen32]="$work/models/Qwen3-32B"
assets32="$work/baseline_assets/gsm8k_06b_32b"
weights[qwen32,canary]="checkpoints/native_margin_three_0.6_32B.pt"
weights[qwen32,citer]="$assets32/citer/confidence_model.pth"
weights[qwen32,collm]="$assets32/collm/CoLLM_Qwen3_0_6B"
weights[qwen32,r2r]="$assets32/r2r/default_router.pt"
weights[qwen32,eagle3]="$work/models/Qwen3-32B-speculator.eagle3"

methods[gemma27]="llm slm canary suffix"
small_models[gemma27]="$work/models/gemma-3-1b-it"
large_models[gemma27]="$work/models/gemma-3-27b-it"
weights[gemma27,canary]="checkpoints/native_margin_three_gemma3_1b_27b.pt"

common_args=(--runtime "$work/vllm-duo" --benchmark-root "$benchmark"
  --context-window 32768 --max-num-seqs "$max_num_seq" --max-num-batched-tokens 32768
  --max-cudagraph-capture-size "$capture_size")
router_args=(--large-batch-stats --queued-flush-positions 256 --queued-wait-rounds 4
  --incremental-penalty --incremental-blocks --reuse-packed-history --compact-steps --overlap-sampling)
entry=baseline/inference.py

configure_method() {
    local key="$pair,$1"
    large=${large_models[$pair]}
    small_model=${small_models[$pair]}
    method_args=()
    case "$1" in
        canary|r2r|citer) method_args=(--checkpoint "${weights[$key]}") ;;
        collm) small_model="${weights[$key]}" ;;
        eagle3) method_args=(--draft-model "${weights[$key]}") ;;
        slm|llm) method_args=(--incremental-penalty) ;;
        suffix|random|entropy|force_slm|force_llm) ;;
        *) echo "Unknown method $1" >&2; exit 1 ;;
    esac
    if [[ -n "${router_source[$key]:-}" ]]; then
        method_args+=(--router-source "${router_source[$key]}")
    fi
}

require_path() {
    if [[ ! -r "$1" || ( -f "$1" && ! -s "$1" ) ]]; then
        echo "Missing or unreadable $1" >&2
        missing=1
    fi
}

check_inputs() {
    local missing=0 need_validation=0 pair method dataset file
    local -a selected
    for file in run.sh "$entry" baseline/{validation,sweep_results}.py inference.py tools/vllm_duo/router.py; do
        require_path "$file"
    done
    require_path "$work/vllm-duo/vllm_dual/routers.py"
    local revision
    revision=$(sed -n 's/^REVISION=//p' container_env.sh)
    if [[ "$(git -C "$work/vllm-duo" rev-parse HEAD)" != "$revision" ]]; then
        echo "Run bash install_container.sh for Duo $revision" >&2
        missing=1
    fi
    for pair in "${pairs[@]}"; do
        [[ -n "${methods[$pair]}" ]] || continue
        read -ra selected <<< "${methods[$pair]}"
        require_path "${large_models[$pair]}/config.json"
        for method in "${selected[@]}"; do
            configure_method "$method"
            require_path "$small_model/config.json"
            if [[ -n "${weights[$pair,$method]:-}" ]]; then require_path "${weights[$pair,$method]}"; fi
            if [[ "$method" == eagle3 && ${#eagle_tokens[@]} -gt 1 ]] ||
               [[ "$method" == suffix && ${#suffix_tokens[@]} -gt 1 ]]; then
                need_validation=1
            fi
            if [[ "$method" == eagle3 ]]; then require_path "${weights[$pair,$method]}/config.json"; fi
            if [[ -n "${router_source[$pair,$method]:-}" ]]; then require_path "${router_source[$pair,$method]}"; fi
        done
    done
    if (( missing )); then echo "Run download.sh, then check the selected pairs and checkpoints." >&2; exit 1; fi
    local data_root
    data_root=$(dirname "$benchmark")
    [[ -s "$benchmark/release.json" ]] || missing=1
    if (( need_validation )) && [[ ! -s "$data_root/timing_dev/manifest.json" ]]; then missing=1; fi
    for dataset in "${datasets[@]}"; do
        [[ -s "$benchmark/tasks/$dataset/validation.jsonl" && -s "$benchmark/tasks/$dataset/test.jsonl" ]] || missing=1
        if (( need_validation )) && [[ ! -s "$data_root/timing_dev/$dataset.jsonl" ]]; then missing=1; fi
    done
    if (( missing )); then bash run.sh baseline/validation.py --work "$data_root"; fi
}

results() {
    local pair configs=()
    for pair in "${pairs[@]}"; do configs+=("$pair" "${methods[$pair]}"); done
    "$python_bin" baseline/sweep_results.py "$output" "$benchmark" "$repeats" "$validation_repeats" \
      "$capture_size" "${datasets[*]}" "${thresholds[*]}" "${eagle_tokens[*]}" "${suffix_tokens[*]}" "${configs[@]}" -- "$@"
}

infer() {
    local split=$1 file=$2 old
    shift 2
    mkdir -p "$(dirname "$file")"
    if [[ -s "$file" && -s "$file.summary.json" ]] && results check "$file" "$split" "$method" "$point"; then return; fi
    for old in "$file" "$file.summary.json" "$file.grades.jsonl"; do
        if [[ -e "$old" ]]; then mv "$old" "$old.partial.$SLURM_JOB_ID.$(date +%s)"; fi
    done
    echo "$pair $dataset $method $split $point $file"
    local -a cmd=(bash run.sh "$entry" "${common_args[@]}" --large-model "$large" --small-model "$small_model"
        "${method_args[@]}" --dataset "$dataset" --router "$method" --split "$split" "$@" --output "$file")
    { printf '%q ' "${cmd[@]}"; printf '\n'; } | tee "$file.command.sh"
    "${cmd[@]}"
    results check "$file" "$split" "$method" "$point"
}

run_task() {
    local pair dataset method point dir i k
    local -a candidates extra=()
    read -r pair dataset method point <<< "$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$1")"
    configure_method "$method"
    dir="$output/$pair/$dataset/$method"
    if [[ "$point" == k* ]]; then
        extra=(--draft-tokens "${point#k}")
    elif [[ "$point" == tune ]]; then
        candidates=("${suffix_tokens[@]}")
        if [[ "$method" == eagle3 ]]; then candidates=("${eagle_tokens[@]}"); fi
        for k in "${candidates[@]}"; do
            point="k$k"
            for ((i=1; i<=validation_repeats; i++)); do
                infer validation "$dir/validation/$point/run$i.jsonl" --draft-tokens "$k"
            done
        done
        point=$(results best "$dir" "$method")
        extra=(--draft-tokens "${point#k}")
        echo "Selected $method $point on validation"
    elif [[ "$point" != fixed ]]; then
        extra=("${router_args[@]}" --threshold "$point")
    fi
    for ((i=1; i<=repeats; i++)); do
        infer test "$dir/test/$point/run$i.jsonl" "${extra[@]}"
    done
}

submit() {
    check_inputs
    mkdir -p "$output/logs"
    local cycle plan count job short_ids
    local -a hold=()
    cycle=$(mktemp -d "$output/logs/sweep.XXXXXX")
    cp "$source_file" "$cycle/sweep.sh"
    plan="$cycle/tasks.txt"
    results plan > "$plan"
    count=$(wc -l < "$plan")
    if (( count == 0 )); then echo "Complete"; return; fi
    unset TMPDIR APPTAINER_TMPDIR APPTAINER_CACHEDIR
    if [[ "$bbh_time" != "$other_time" ]]; then hold=(--hold); fi
    job=$(sbatch --parsable --account="${SWEEP_ACCOUNT:-ec403}" --partition=accel --gpus="${SWEEP_GPUS:-a100_80:1}" \
      --nodes=1 --ntasks=1 --cpus-per-task=8 --mem="${SWEEP_MEM:-64G}" "${hold[@]}" --time="$bbh_time" \
      --job-name="canary-b$max_num_seq" --array="0-$((count - 1))%$max_parallel" \
      --chdir="$PWD" --output="$cycle/%A_%a.log" --export=ALL \
      "$cycle/sweep.sh" run "$plan")
    job=${job%%;*}
    if [[ ${#hold[@]} -gt 0 ]]; then
        short_ids=$(awk -v job="$job" '$2!="bbh" {printf "%s%s_%d", sep,job,NR-1; sep=","}' "$plan")
        if [[ -n "$short_ids" ]] && ! scontrol update JobId="$short_ids" TimeLimit="$other_time"; then
            scancel "$job"
            exit 1
        fi
        scontrol release "$job"
    fi
    echo "Array $job | B$max_num_seq | $count tasks | $plan"
}

if [[ -n ${SLURM_ARRAY_TASK_ID:-} && ${1:-} == run && $# == 2 ]]; then
    run_task "$2"
else
    source_file=$(realpath "$0")
    cd "$(dirname "$source_file")"
    case "${1:-}" in
        run) submit ;;
        plan) results plan ;;
        check) check_inputs ;;
        report) mkdir -p "$output"; results report ;;
        *) echo "Usage: bash sweep.sh {plan|check|run|report} [--max-num-seqs N]" >&2; exit 1 ;;
    esac
fi
