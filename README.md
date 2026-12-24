# CAMAB 复现与延展实验（本地 Qwen2.5-7B-Instruct · 4-bit）

本项目是对论文 **Context Attribution with Multi-Armed Bandit Optimization**（CAMAB，
Pan et al., *Findings of ACL 2026*, [arXiv:2506.19977](https://arxiv.org/abs/2506.19977)）
的本地复现与两项延展实验：

1. **复现**：用本地 4-bit `Qwen2.5-7B-Instruct` 替代论文的 Together API，在
   HotpotQA / CNN-DailyMail / TyDi QA 三个数据集上对比 CAMAB（MAB）、LOO、SHAP、Random。
2. **早停（Early Stopping）**：CAMAB 每样本固定 40 次模型查询；研究能否用 LinTS 后验
   收敛信号提前停止，在几乎不掉归因质量的前提下进一步减少查询。
3. **上下文修剪（Context Pruning）**：把 CAMAB 学到的段归因分数 θ 用回 RAG 上下文裁剪，
   比较不同保留比例 / 自适应阈值与 LOO、SHAP、BM25、随机、oracle 的 token 节省与答题正确率。

代码基于官方仓库 [pd90506/camab](https://github.com/pd90506/camab)（MIT）：
`llmexp/` 为官方包的副本并加入了本地 Qwen / 4-bit 适配，`repro/` 与 `ours/` 为本项目新增。

完整实验报告见 [`docs/EXPERIMENT_REPORT.md`](docs/EXPERIMENT_REPORT.md)，
全部数据表与复现记录见 [`docs/REPRO_RESULTS.md`](docs/REPRO_RESULTS.md)。

---

## 主要结果

指标约定：按 θ 从大到小**删掉 top-k 段**后，计算
`log_prob_drop = mean_t[log p(r_t | 删段上下文) − log p(r_t | 全上下文)]`（**越负越好**）
与 `BERTScore = F1(扰动回答, 原回答)`（**越低越好**，说明删掉的段确实影响回答）。
表中为 mean ± SE；`n_calls` 为每样本模型调用次数。

### 1. 复现（hotpot, n=100, max_segments=40, n_perturb=40）

| method | lpd_k1 | lpd_k3 | lpd_k5 | bert_k1 | bert_k3 | bert_k5 | n_calls |
|---|---|---|---|---|---|---|---|
| **MAB (CAMAB)** | **−0.572±0.058** | **−0.853±0.067** | **−0.915±0.068** | **0.509±0.021** | **0.382±0.016** | **0.372±0.016** | **40** |
| LOO | −0.595±0.058 | −0.843±0.068 | −0.887±0.071 | 0.500±0.021 | 0.403±0.018 | 0.377±0.016 | 19–41 |
| SHAP | −0.503±0.059 | −0.725±0.069 | −0.820±0.071 | 0.582±0.024 | 0.452±0.021 | 0.423±0.020 | 43 |
| Random | −0.022±0.008 | −0.081±0.017 | −0.138±0.023 | 0.769±0.023 | 0.703±0.024 | 0.645±0.023 | 0 |

- 三个数据集一致的排序：**MAB ≈ LOO > SHAP >> Random**。MAB 用固定 40 次查询达到与
  LOO 同档的质量；配对 bootstrap 下 MAB 在 hotpot/cnn 全 k 显著优于 SHAP，在 cnn 上
  LOO 于 k1/k3 显著更好（k5 打平），tydi 上两者基本打平。
- hotpot 的 `max_segments=20 / 60` 与 n=20 pilot 量级一致。
- cnn / tydi 的完整表与配对 bootstrap 见 [`docs/EXPERIMENT_REPORT.md`](docs/EXPERIMENT_REPORT.md) §3.1.2。

### 2. 早停（hotpot n=100，100 条完整 40 轮轨迹）

| 变体 | 平均查询数 | 节省 | lpd_k3 | lpd_k5 | bert_k3 |
|---|---|---|---|---|---|
| fix40（同轨迹 40 轮对照） | 40.0 | 0% | −0.845±0.064 | −0.917±0.065 | 0.376±0.018 |
| **sd0.1min10p2（后验 sd 早停）** | **35.4** | **11.5%** | −0.842±0.064 | −0.912±0.066 | 0.389±0.018 |
| fix30（固定截断 30 轮） | 30.0 | 25.0% | −0.779±0.061 | −0.842±0.064 | 0.398±0.018 |
| p3min10k5（top-5 稳定 p3） | 28.6 | 28.6% | −0.807±0.065 | −0.877±0.067 | 0.400±0.018 |

- 规则 `sd`：连续 `patience=2` 轮 `max_i sd_i(t) ≤ τ=0.1`（且 `t ≥ 10`）即停；82% 样本提前停，
  中位 36.5 轮。6 项质量指标与同轨迹 40 轮对照的 Δ ≈ 0、95% CI 全含 0。
- 固定截断 30 轮 / top-5 稳定性规则在 k3、k5 上显著变差（CI 不含 0）；θ 排序到 40 轮
  仍在变化，后验 sd 是更可靠的收敛信号。详细规则扫描见报告 §3.2。

### 3. 上下文修剪（hotpot validation, n=100）

| condition | answer_hit | token_saving_pct | sf_recall |
|---|---|---|---|
| full | 0.510 | 0.0 | 1.000 |
| **mab_pos（保留 θ>0）** | **0.540** | **41.0** | 0.915 |
| mab_p25 | 0.520 | 68.9 | 0.785 |
| mab_p50 | 0.510 | 45.5 | 0.911 |
| loo_p50 | 0.520 | 43.5 | 0.941 |
| shap_p50 | 0.520 | 46.3 | 0.854 |
| bm25_p50 | 0.490 | 42.3 | 0.908 |
| random_p50 | 0.380 | 47.4 | 0.505 |
| oracle（只留 gold SF） | 0.600 | 90.6 | 1.000 |

- MAB 删掉 45–69% 输入 token 时 answer_hit 与 full 持平；`mab_pos`（删 41%）为最优实用策略。
- 配对 bootstrap（answer_hit）：`mab_p50 vs random_p50` **+0.130 [+0.040, +0.220]**，
  `mab_p25 vs random_p25` **+0.170 [+0.080, +0.260]**；与 LOO@50 / SHAP@50 / BM25@50 同档。

![Pareto](output/ours/fig_compression_pareto_n100_max40.png)

---

## 仓库结构

```
.
├── llmexp/                      # 官方 CAMAB 包（含本地 Qwen / 4-bit 适配）
│   ├── data/                    # hotpot / cnn / tydi 数据集加载（EvalDataset）
│   ├── explainer/               # mab_explainer.py, shap.py, leave_one_out.py, contextcite.py
│   ├── experiments/             # run_evaluation.py（统一入口，支持 --model local_qwen）
│   ├── llm/                     # Together API 封装 + smollm.py（本地 HF 模型包装器）
│   └── utils/                   # evaluation.py（归因/评测循环）、config.py、hotpot_helper.py
├── repro/                       # 复现主矩阵脚本
│   ├── run_pilot.sh             # hotpot n=20 pilot（4 方法）
│   ├── run_matrix.sh            # 通用入口：<dataset> <max_seg> <n> [n_perturb] [methods...]
│   ├── run_m2_chain.sh          # hotpot：max40 四方法 + max20(mab,shap) + max60(mab)
│   ├── run_m2_remaining.sh      # cnn / tydi：两卡并行（CNN_GPU / TYDI_GPU）
│   └── summarize.py             # 汇总 output/results CSV → markdown 表 / JSON
├── ours/                        # 延展实验脚本
│   ├── mab_early_stop.py        # TrajectoryMABExplainer：逐轮轨迹 + 早停规则
│   ├── run_early_stop_traj.py   # 记录 100 条 40 轮轨迹
│   ├── sweep_early_stop_rules.py# 离线规则扫描（停止轮数统计）
│   ├── run_early_stop_eval.py   # 按规则取 t* 的 θ 写入标准 attr_cache 并评测
│   ├── eval_early_stop.py       # 早停汇总表 + 配对 bootstrap
│   ├── build_val_samples.py     # 修剪实验：validation split 重采样（带 gold）
│   ├── run_attribution_val.py   # 修剪实验：mab / loo / shap 归因
│   ├── compression_selectors.py # top-p / θ>0 / BM25 选择器
│   ├── run_compression.py       # 18 个修剪条件重新回答
│   ├── eval_compression.py      # answer_hit / SQuAD-F1 / BERTScore / 配对 bootstrap
│   ├── plot_compression.py      # Pareto 图
│   └── run_exp_b.sh             # 修剪实验一键脚本（build / attr / gen / eval / plot）
├── docs/
│   ├── EXPERIMENT_REPORT.md     # 实验报告（问题简述 / 模型介绍 / 三实验 / 总结）
│   └── REPRO_RESULTS.md         # 复现详表：全部 block、配对 bootstrap、产物清单
├── output/                      # 随仓库提交的精选结果（大文件见下方说明）
│   ├── results/                 # 各方法指标 CSV
│   ├── summaries/               # summarize.py 输出 JSON
│   ├── ours/                    # 早停汇总、修剪指标与 Pareto 图
│   └── test_data/               # seed=42 采样得到的共享样本
├── requirements.txt
├── setup.py
└── LICENSE
```

`output/attr_cache/`、长轨迹 `output/ours/mab_traj_*.jsonl`、修剪生成
`output/ours/compression/*.jsonl` 与 `logs/` 等大文件未提交，均可由脚本重新生成。

---

## 环境与依赖

- **硬件**：单张 GPU（Qwen2.5-7B-Instruct 4-bit 推理约 7.1 GB 显存；BERTScore 的
  roberta-large 另需约 1.5 GB；早停/修剪评测每个变体各占 1 卡）。
- **模型**：`Qwen2.5-7B-Instruct`。`--local_model_path`（或环境变量 `CAMAB_MODEL_PATH`）
  接受 HuggingFace 模型名或本地权重目录，默认 `Qwen/Qwen2.5-7B-Instruct`。
- **4-bit 加载**：脚本默认 `CAMAB_LOAD_IN_4BIT=1`，用 bitsandbytes 以 4-bit NF4
  （double quant，bf16 计算）加载；设为 `0` 则按 bf16 加载完整权重。
- **数据**：首次运行由 `datasets` 自动下载 `hotpotqa/hotpot_qa`（fullwiki）、
  `abisee/cnn_dailymail`（1.0.0）、`google-research-datasets/tydiqa`（primary_task）；
  首次评测会下载 BERTScore 的 `roberta-large`（离线环境请预先缓存）。

```bash
pip install -r requirements.txt
pip install -e .
python -m spacy download en_core_web_sm
```

常用环境变量：

| 变量 | 作用 | 默认 |
|---|---|---|
| `CAMAB_LOAD_IN_4BIT` | `1` = 4-bit NF4 加载，`0` = bf16 | 脚本内默认 `1` |
| `CAMAB_MODEL_PATH` / `MODEL_PATH` | 模型权重路径或 HF 模型名 | `Qwen/Qwen2.5-7B-Instruct` |
| `CUDA_ID` | 指定 `CUDA_VISIBLE_DEVICES` | `0` |
| `PY` | 指定 Python 解释器 | `python` |
| `BATCH` | 修剪生成阶段的 batch size | `8` |

---

## 快速开始

```bash
# 1) 冒烟（hotpot n=2, 4 轮）
python llmexp/experiments/run_evaluation.py \
  --explainer mab --dataset_name hotpot --model local_qwen \
  --n_sample 2 --n_perturb 4 --max_segments 40 --mode both

# 2) pilot（hotpot n=20，4 方法）
N=20 bash repro/run_pilot.sh

# 3) 主矩阵
bash repro/run_m2_chain.sh          # hotpot：max40 四方法 + max20 + max60
bash repro/run_m2_remaining.sh      # cnn + tydi（默认 GPU0/GPU1 并行）
#    单卡可顺序执行：
#    CUDA_ID=0 bash repro/run_matrix.sh cnn  40 100 40 mab loo shap random
#    CUDA_ID=0 bash repro/run_matrix.sh tydi 40 100 40 mab loo shap random

# 4) 汇总
python repro/summarize.py --dataset hotpot --n 100 --max-seg 40 \
  --methods mab loo shap random --json-out output/summaries/hotpot_n100_max40.json
python repro/summarize.py --dataset cnn  --n 100 --max-seg 40 \
  --methods mab loo shap random --json-out output/summaries/cnn_n100_max40.json
python repro/summarize.py --dataset tydi --n 100 --max-seg 40 \
  --methods mab loo shap random --json-out output/summaries/tydi_n100_max40.json
```

### 早停实验

需要先有 hotpot max40 的 baseline（`output/results/local_qwen_hotpot_mab_iter_40_n100_max40.csv`，
仓库已附带；重跑需先完成上面的复现主矩阵）。

```bash
# 1) 记录 100 条完整 40 轮轨迹（~30 分钟，GPU）
python ours/run_early_stop_traj.py --n_sample 100 --max_segments 40 --cuda_id 0
# 2) 离线规则扫描（CPU，不调用模型）
python ours/sweep_early_stop_rules.py
# 3) 4 个变体的评测（各占 1 张 GPU；fix40 是同轨迹 40 轮对照）
python ours/run_early_stop_eval.py --fixed_iter 40 --tag fix40 --cuda_id 0
python ours/run_early_stop_eval.py --rule sd --tau 0.1 --min_iter 10 --patience 2 --tag sd0.1min10p2 --cuda_id 0
python ours/run_early_stop_eval.py --fixed_iter 30 --tag fix30 --cuda_id 0
python ours/run_early_stop_eval.py --rule topk --patience 3 --min_iter 10 --k_stab 5 --mode ordered --tag p3min10k5 --cuda_id 0
# 4) 汇总（质量表 + 配对 bootstrap + 规则扫描表）
python ours/eval_early_stop.py --n_sample 100 --max_segments 40
```

### 上下文修剪实验（代码中沿用 "实验 B / compression" 命名）

```bash
bash ours/run_exp_b.sh build              # CPU：validation 重采样 n=100（seed=42，带 gold）
CUDA_ID=0 bash ours/run_exp_b.sh attr     # GPU：mab -> loo -> shap 归因 θ
CUDA_ID=0 bash ours/run_exp_b.sh gen      # GPU：18 条件 × 100 样本重新回答（可断点续跑）
bash ours/run_exp_b.sh eval               # 指标 + 配对 bootstrap（需 BERTScore）
bash ours/run_exp_b.sh plot               # Pareto 图
# 小规模冒烟：N=20 bash ours/run_exp_b.sh gen
```

---

## 与官方仓库的差异

`llmexp/` 中仅做了运行本地模型所必需的改动，评测协议与各 explainer 未动：

- `llmexp/llm/smollm.py`：支持 `CAMAB_LOAD_IN_4BIT=1` 的 4-bit NF4 双量化加载（默认 bf16）；
  新增 `get_logprobs_from_segments`，对给定回答固定 token 计算逐 token log 概率。
- `llmexp/llm/qwen.py`：新增 `QwenWrapper` 本地 HuggingFace 包装器及其
  `generate_from_segments` 接口（返回带 `.text` 的对象）。
- `llmexp/experiments/run_evaluation.py`：`--model` 新增 `local_qwen` 选项，
  新增 `--local_model_path`（默认取 `CAMAB_MODEL_PATH` 或 `Qwen/Qwen2.5-7B-Instruct`）。
- `llmexp/data/hotpot.py`、`llmexp/data/__init__.py`：hotpot 样本附带
  `supporting_facts_indices`（用于 gold supporting-facts 评测）；`HotpotDataset` 默认
  split 改为 `validation`（主矩阵采样仍显式传 `test`）。
- 新增 `repro/`（复现脚本）与 `ours/`（早停、修剪实验）。
- 未包含官方的 Together-API / ContextCite / supporting-facts 分析脚本；本仓库实验均用
  本地 `local_qwen` 运行。

---

## 引用与致谢

如果使用本仓库的代码或结果，请引用原论文与官方仓库：

```bibtex
@inproceedings{pan2026camab,
  title         = {Context Attribution with Multi-Armed Bandit Optimization},
  author        = {Pan, Deng and Murugesan, Keerthiram and Hua, Ting and
                   Moniz, Nuno and Chawla, Nitesh V.},
  booktitle     = {Findings of the Association for Computational Linguistics: ACL 2026},
  year          = {2026},
  eprint        = {2506.19977},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2506.19977}
}
```

- 官方代码：<https://github.com/pd90506/camab>
- 实验报告：[`docs/EXPERIMENT_REPORT.md`](docs/EXPERIMENT_REPORT.md)
- 复现详表：[`docs/REPRO_RESULTS.md`](docs/REPRO_RESULTS.md)

## License

MIT — 见 [LICENSE](LICENSE)。`llmexp/` 源自 [pd90506/camab](https://github.com/pd90506/camab)
（MIT，Copyright (c) 2026 Deng Pan and the CAMAB authors）。
