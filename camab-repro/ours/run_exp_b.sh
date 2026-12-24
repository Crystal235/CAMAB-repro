#!/usr/bin/env bash
# 实验 B（CAMAB 引导的上下文压缩 / RAG 上下文裁剪）一键脚本
# 用法：
#   bash ours/run_exp_b.sh build                 # CPU：生成 validation samples（带 gold answer / supporting facts）
#   CUDA_ID=1 bash ours/run_exp_b.sh attr        # GPU：mab -> loo -> shap 归因（可断点续跑）
#   CUDA_ID=1 bash ours/run_exp_b.sh gen         # GPU：18 条件 × n 样本批量生成（可断点续跑）
#   bash ours/run_exp_b.sh eval                  # CPU/GPU：指标 + 配对 bootstrap
#   bash ours/run_exp_b.sh plot                  # CPU：Pareto 图
#   N=20 bash ours/run_exp_b.sh ...              # 18 条件全量时默认 n=100
set -u
cd "$(dirname "$0")/.."
PY=${PY:-python}
N=${N:-100}
MAXSEG=${MAXSEG:-40}
CUDA_ID=${CUDA_ID:-0}
MODEL_PATH=${MODEL_PATH:-Qwen/Qwen2.5-7B-Instruct}
export CAMAB_LOAD_IN_4BIT=${CAMAB_LOAD_IN_4BIT:-1}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

STAGE=${1:-all}
mkdir -p logs

if [ "$STAGE" = "build" ] || [ "$STAGE" = "all" ]; then
  $PY ours/build_val_samples.py --n_sample "$N" --max_segments "$MAXSEG"
fi

if [ "$STAGE" = "attr" ] || [ "$STAGE" = "attr_mab" ] || [ "$STAGE" = "all" ]; then
  METHODS=${METHODS:-"mab loo shap"}
  if [ "$STAGE" = "attr_mab" ]; then METHODS=mab; fi
  echo "[$(date)] attr start ($METHODS) cuda=$CUDA_ID -> logs/ours_attr_val.log"
  $PY ours/run_attribution_val.py --methods $METHODS --n_sample "$N" \
      --max_segments "$MAXSEG" --cuda_id "$CUDA_ID" \
      --local_model_path "$MODEL_PATH" > "logs/ours_attr_val_n${N}_cuda${CUDA_ID}.log" 2>&1
  echo "[$(date)] attr done exit=$?"
fi

if [ "$STAGE" = "gen" ] || [ "$STAGE" = "all" ]; then
  echo "[$(date)] gen start cuda=$CUDA_ID -> logs/ours_compression_gen.log"
  $PY ours/run_compression.py --n_sample "$N" --max_segments "$MAXSEG" \
      --cuda_id "$CUDA_ID" --local_model_path "$MODEL_PATH" \
      --batch_size "${BATCH:-8}" > "logs/ours_compression_gen_n${N}_cuda${CUDA_ID}.log" 2>&1
  echo "[$(date)] gen done exit=$?"
fi

if [ "$STAGE" = "eval" ] || [ "$STAGE" = "all" ]; then
  $PY ours/eval_compression.py \
      --n_sample "$N" --max_segments "$MAXSEG"
fi

if [ "$STAGE" = "plot" ] || [ "$STAGE" = "all" ]; then
  $PY ours/plot_compression.py --n_sample "$N" --max_segments "$MAXSEG"
fi
