#!/usr/bin/env bash
# M2 remaining blocks: cnn and tydi in parallel on two GPUs,
# methods mab -> loo -> shap -> random, max_segments=40, n=100, n_perturb=40.
# Use CNN_GPU / TYDI_GPU to pick devices (default 0 / 1).
# On a single-GPU machine run the two chains sequentially instead:
#   CUDA_ID=0 bash repro/run_matrix.sh cnn  40 100 40 mab loo shap random
#   CUDA_ID=0 bash repro/run_matrix.sh tydi 40 100 40 mab loo shap random
set -u
cd "$(dirname "$0")/.."
export CAMAB_LOAD_IN_4BIT=${CAMAB_LOAD_IN_4BIT:-1}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
mkdir -p logs
CNN_GPU=${CNN_GPU:-0}
TYDI_GPU=${TYDI_GPU:-1}

( echo "[$(date)] === CNN chain start (GPU${CNN_GPU}) ==="
  CUDA_ID=$CNN_GPU TAG=matrix bash repro/run_matrix.sh cnn 40 100 40 mab loo shap random
  echo "[$(date)] === CNN CHAIN DONE exit=$? ===" ) > logs/m2_chain_cnn.log 2>&1 &
PID_CNN=$!

( echo "[$(date)] === TYDI chain start (GPU${TYDI_GPU}) ==="
  CUDA_ID=$TYDI_GPU TAG=matrix bash repro/run_matrix.sh tydi 40 100 40 mab loo shap random
  echo "[$(date)] === TYDI CHAIN DONE exit=$? ===" ) > logs/m2_chain_tydi.log 2>&1 &
PID_TYDI=$!

echo "[$(date)] launched cnn(pid=$PID_CNN,gpu$CNN_GPU) and tydi(pid=$PID_TYDI,gpu$TYDI_GPU)"
wait $PID_CNN; rc1=$?
wait $PID_TYDI; rc2=$?
echo "[$(date)] M2 REMAINING DONE cnn_rc=$rc1 tydi_rc=$rc2"
