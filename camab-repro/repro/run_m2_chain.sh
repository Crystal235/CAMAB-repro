#!/usr/bin/env bash
# M2 main reproduction chain (hotpot first): runs blocks sequentially, resumable per sample.
set -u
cd "$(dirname "$0")/.."
TAG=matrix
export TAG
run_block() { echo "[$(date)] === BLOCK $* ==="; bash repro/run_matrix.sh "$@"; }
run_block hotpot 40 100 40 mab loo shap random
run_block hotpot 20 100 40 mab shap
run_block hotpot 60 100 40 mab
echo "[$(date)] M2 CHAIN DONE"
