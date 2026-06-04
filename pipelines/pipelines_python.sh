#!/usr/bin/env bash
set -euo pipefail
source .venv/bin/activate

# Keep logs small: disable tqdm / Lightning progress bars in child Python jobs.
export TQDM_DISABLE=1

# -----------------------------
# Config
# -----------------------------
N_REPEATS="${N_REPEATS:-20}"
EXP_SEED_START="${EXP_SEED_START:-1800}"

# GPU jobs: one concurrent job per GPU in GPU_IDS
GPU_IDS_STR="${GPU_IDS:-0}"
read -r -a GPU_IDS <<< "$GPU_IDS_STR"
declare -a GPU_PIDS=()

N_THREADS_GPU="${N_THREADS_GPU:-1}"

# CPU jobs (DeepACE)
MAX_CPU_JOBS="${MAX_CPU_JOBS:-1}"
N_THREADS_CPU="${N_THREADS_CPU:-5}"

LOGDIR="${LOGDIR:-logs}"
mkdir -p "$LOGDIR"

# -----------------------------
# Helpers
# -----------------------------

launch_gpu_task () {
  local name="$1"; shift
  local threads="$1"; shift
  local gpu_idx gpu pid

  while true; do
    for gpu_idx in "${!GPU_IDS[@]}"; do
      pid="${GPU_PIDS[$gpu_idx]:-}"
      if [[ -z "$pid" ]] || ! kill -0 "$pid" 2>/dev/null; then
        gpu="${GPU_IDS[$gpu_idx]}"
        (
          if [[ "${FORCE_CPU:-}" == "1" ]]; then
            export CUDA_VISIBLE_DEVICES=""
          else
            export CUDA_VISIBLE_DEVICES="$gpu"
          fi
          export OMP_NUM_THREADS="$threads"
          export MKL_NUM_THREADS="$threads"
          export OPENBLAS_NUM_THREADS="$threads"
          export NUMEXPR_NUM_THREADS="$threads"
          export VECLIB_MAXIMUM_THREADS="$threads"

          echo "[START $(date -Is)] $name gpu=$gpu threads=$threads cmd: python $*"
          python -u "$@"
          echo "[DONE  $(date -Is)] $name gpu=$gpu"
        ) &
        GPU_PIDS[$gpu_idx]=$!
        return
      fi
    done

    wait -n
  done
}

launch_cpu_task () {
  local name="$1"; shift
  local threads="$1"; shift

  (
    export CUDA_VISIBLE_DEVICES=""
    export OMP_NUM_THREADS="$threads"
    export MKL_NUM_THREADS="$threads"
    export OPENBLAS_NUM_THREADS="$threads"
    export NUMEXPR_NUM_THREADS="$threads"
    export VECLIB_MAXIMUM_THREADS="$threads"

    echo "[START $(date -Is)] $name threads=$threads cmd: python $*"
    python -u "$@"
    echo "[DONE  $(date -Is)] $name"
  ) &

  while (( $(jobs -pr | wc -l) >= MAX_CPU_JOBS )); do
    wait -n
  done
}

safe () { echo "$1" | tr '/: =+' '____'; }

# -----------------------------
# Build & run tasks
# -----------------------------
for i in $(seq 0 $((N_REPEATS - 1))); do
  EXP_SEED=$((EXP_SEED_START + i))
  echo "=== Enqueue repeat $((i + 1))/${N_REPEATS}: exp_seed=${EXP_SEED} ==="

  for dataset in mimic_extract_tau10 mimic_extract mimic_extract_tau20 mimic_extract_complex_tau10 mimic_extract_complex mimic_extract_complex_tau20; do

    launch_gpu_task "$(safe "sep_mimic_seed${EXP_SEED}_${dataset}")" "$N_THREADS_GPU" \
      pipelines/train_dltmle_correct.py +dataset=${dataset} +model=dltmle_correct_tuned_tau15_numz5 exp.seed="${EXP_SEED}"

    launch_gpu_task "$(safe "d3_mimic_seed${EXP_SEED}_${dataset}")" "$N_THREADS_GPU" \
      pipelines/train_d3.py +dataset=${dataset} +model=d3_tuned_tau15_numz5 exp.seed="${EXP_SEED}"

    launch_gpu_task "$(safe "igc_mimic_seed${EXP_SEED}_${dataset}")" "$N_THREADS_GPU" \
      pipelines/train_igc.py +dataset=${dataset} +model=igc_tuned_tau15_numz5 exp.seed="${EXP_SEED}"

    launch_cpu_task "$(safe "ace_mimic_seed${EXP_SEED}_${dataset}")" "$N_THREADS_CPU" \
      pipelines/train_deepace.py +dataset=${dataset} +model=deepace_tuned_tau15_numz5 exp.seed="${EXP_SEED}"

  done
done

wait
echo "All tasks finished."
