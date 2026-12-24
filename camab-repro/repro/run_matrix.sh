#!/usr/bin/env bash
# Generic runner for CAMAB reproduction matrix.
# Usage: bash repro/run_matrix.sh <dataset> <max_segments> <n_sample> [n_perturb] [methods...]
# Env: CUDA_ID (default 0), CAMAB_LOAD_IN_4BIT (default 1), PY, MODEL_PATH, TAG (log prefix, default "matrix")
# Example: bash repro/run_matrix.sh hotpot 40 100 40 mab loo shap random
set -u
cd "$(dirname "$0")/.."
DATASET=${1:?dataset}
MAXSEG=${2:?max_segments}
N=${3:?n_sample}
NPERT=${4:-40}
shift $(( $# > 4 ? 4 : $# ))
METHODS=${*:-"mab loo shap random"}
PY=${PY:-python}
export CAMAB_LOAD_IN_4BIT=${CAMAB_LOAD_IN_4BIT:-1}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CUDA_ID=${CUDA_ID:-0}
MODEL_PATH=${MODEL_PATH:-Qwen/Qwen2.5-7B-Instruct}
TAG=${TAG:-matrix}
mkdir -p logs
for exp in $METHODS; do
  log="logs/${TAG}_${DATASET}_${exp}_n${N}_it${NPERT}_max${MAXSEG}.log"
  echo "[$(date)] start $exp -> $log"
  $PY llmexp/experiments/run_evaluation.py \
     --explainer "$exp" --dataset_name "$DATASET" --model local_qwen \
     --local_model_path "$MODEL_PATH" \
     --n_sample "$N" --n_perturb "$NPERT" --max_segments "$MAXSEG" \
     --mode both --cuda_id "$CUDA_ID" > "$log" 2>&1
  echo "[$(date)] done $exp exit=$?"
done
