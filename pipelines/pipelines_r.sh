#!/usr/bin/env bash
set -euo pipefail
source .venv/bin/activate

# -----------------------------
# Config
# -----------------------------
N_REPEATS="${N_REPEATS:-20}"
EXP_SEED_START="${EXP_SEED_START:-1800}"

MAX_JOBS="${MAX_JOBS:-10}"
N_THREADS="${N_THREADS:-1}"

LOGDIR="${LOGDIR:-logs}"
mkdir -p "$LOGDIR"

# -----------------------------
# Helpers
# -----------------------------
launch_task () {
  local name="$1"; shift
  local threads="$1"; shift

  (
    export OMP_NUM_THREADS="$threads"
    export MKL_NUM_THREADS="$threads"
    export OPENBLAS_NUM_THREADS="$threads"
    export NUMEXPR_NUM_THREADS="$threads"
    export VECLIB_MAXIMUM_THREADS="$threads"

    echo "[START $(date -Is)] $name threads=$threads cmd: python $*"
    python -u "$@"
    echo "[DONE  $(date -Is)] $name"
  ) &

  while (( $(jobs -pr | wc -l) >= MAX_JOBS )); do
    wait -n || true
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

    launch_task "$(safe "ltmle_mimic_seed${EXP_SEED}_${dataset}")" "$N_THREADS" \
      pipelines/train_ltmle_capo.py +dataset=${dataset} +model=ltmle exp.seed="${EXP_SEED}"

    launch_task "$(safe "gcomp_mimic_seed${EXP_SEED}_${dataset}")" "$N_THREADS" \
      pipelines/train_ltmle_capo.py +dataset=${dataset} +model=gcomp exp.seed="${EXP_SEED}"

  done
done

wait || true
echo "All tasks finished."
