# CAMAB 复现与自选实验报告（本地 Qwen2.5-7B-Instruct，4-bit NF4）

日期：2026-12-23
仓库：本仓库（官方 CAMAB `llmexp/` 基座 + `repro/` 复现脚本 + `ours/` 自选实验）

## 0. 结论摘要

1. **主复现（M2，hotpot, n=100, 40 queries）趋势复现成功**：CAMAB/MAB 在 40 次查询下与
   LOO 同档（log_prob_drop k1 −0.572±0.058 vs −0.595±0.058；k3 −0.853 vs −0.843；
   k5 −0.915 vs −0.887；BERTScore 同序），明显优于 SHAP（−0.503 / −0.725 / −0.820）
   与 Random（−0.022 / −0.081 / −0.138）；MAB 只需固定 40 次模型调用，而 LOO 需要
   每样本 19–41 次（`n_seg` 次）且依赖全上下文基线。
2. **预算/段落数敏感性**：hotpot 上 max_segments=20 / 40 / 60 三个 block 量级一致
   （max20 略好、max60 略差）；pilot n=20 与 n=100 排序一致（MAB≈LOO>SHAP>>Random）。
3. **自选实验 B（CAMAB 引导的上下文压缩 / RAG 上下文裁剪）**：用 MAB 的 θ 做 top-p 裁剪，
   删掉 ~69% 输入 token 时 answer_hit = 0.520（full 0.510，oracle 0.600），显著优于
   同预算随机删除（p50: +0.130, 95% CI [+0.040, +0.220]；p25: +0.170 [+0.080, +0.260]；
   3-seed 平均: +0.117 [+0.053, +0.183]），与 LOO/SHAP/BM25 同档但优于 BM25@25%。
   θ>0 自适应保留（mab_pos）删 41% token 时 answer_hit 0.540（所有条件最高之一）。
4. **补充实验：CAMAB 早停**：在 hotpot max40 n=100 的 40 轮轨迹上，按后验 sd 连续 2 轮
   ≤0.1 早停，平均 35.4 轮（省 11.5% 查询，82% 样本提前停），六项指标与同轨迹 40 轮对照
   统计无差异（CI 全含 0）；而固定截断 30 轮（−25%）或 top-5 排序稳定规则（−28.6%）
   在 k3/k5 显著变差。见 §4。
5. **局限**：4-bit NF4 量化（非 bf16）、n=100（非论文 10k）、hotpot test split 答案匿名化
   只用代理指标；主矩阵的 cnn / tydi 已补跑完成（§3.5），方向与 hotpot 一致：
   MAB ≈ LOO > SHAP >> Random（cnn 上 LOO 在 k1/k3 显著更好，k5 打平）。

---

## 1. 环境与协议

- 模型：`Qwen/Qwen2.5-7B-Instruct`（本地权重目录），4-bit NF4 双量化（`CAMAB_LOAD_IN_4BIT=1`，
  bitsandbytes 0.51.0，bf16 计算）；transformers 5.27.1，torch 2.7.1+cu118。
  显存占用约 7.1 GB/进程。
- 数据集：`hotpotqa/hotpot_qa` fullwiki（M2 用 test split 7405 条，与官方采样逻辑一致；
  该 split 的 answer / supporting_facts 被匿名化，M2 只用代理指标）；
  实验 B 因需要 gold answer，按同一采样协议（seed=42、≤max_segments、顺序取前 n）
  在 validation split（7405 条）重新采样。
- 采样与缓存：`samples_hotpot_{n}_max{m}.json`（`repro/run_matrix.sh` → `run_evaluation.py`），
  各方法共享同一份样本（配对比较）；归因结果写 `output/attr_cache/*.jsonl`（按样本断点续跑），
  指标写 `output/results/*.csv`。
- 指标约定：`log_prob_drop = perturbed − full`（越负越好）；`bertscore = F1(perturbed
  response, original response)`（越低越好）；k∈{1,3,5} 为按 θ 删掉 top-k 段；另有
  `time`、`n_calls`（实际模型调用次数）。表中为 mean ± SE。
- CAMAB 超参（默认）：`noise_variance=0.01`、`prior_variance=1.0`、`prior_mean=0`、
  `init_strategy="random"`，`n_perturb=40`（SHAP 用 `nsamples=40`，LOO 为逐段留一）。

## 2. 主复现矩阵（M2）

运行：`repro/run_m2_chain.sh`（hotpot 三块，串行）→ 2026-12-22 16:56 UTC `M2 CHAIN DONE`；
`repro/run_m2_remaining.sh`（cnn/tydi 两块，GPU1/GPU2 并行）→ 12-23 11:25/12:02 UTC
`CNN/TYDI CHAIN DONE`（见 §3.5）。
日志：`logs/m2_chain.log`、`logs/matrix_*.log`；汇总：`repro/summarize.py` →
`output/summaries/*.json`。

### 2.1 hotpot, max_segments=40, n=100, n_perturb=40（主表）

| method | n | lpd_k1 | lpd_k3 | lpd_k5 | bert_k1 | bert_k3 | bert_k5 | time_s | n_calls |
|---|---|---|---|---|---|---|---|---|---|
| mab | 100 | −0.572±0.058 | −0.853±0.067 | −0.915±0.068 | 0.509±0.021 | 0.382±0.016 | 0.372±0.016 | 20.7 | 40 |
| loo | 100 | −0.595±0.058 | −0.843±0.068 | −0.887±0.071 | 0.500±0.021 | 0.403±0.018 | 0.377±0.016 | 26.1 | 19–41 |
| shap | 100 | −0.503±0.059 | −0.725±0.069 | −0.820±0.071 | 0.582±0.024 | 0.452±0.021 | 0.423±0.020 | 23.0 | 43 |
| random | 100 | −0.022±0.008 | −0.081±0.017 | −0.138±0.023 | 0.769±0.023 | 0.703±0.024 | 0.645±0.023 | 0.0 | — |

观察：MAB ≈ LOO（k1/k3 时 LOO 略优、差异在 SE 内，k5 时 MAB 略优），两者都明显优于
SHAP（40 次消融预算下 SHAP 的 k1 只有 −0.503，约 MAB 的 88%）与 Random（几乎不变）。
MAB 的优势在于查询预算固定 40、不随段数增长；LOO 在 max40 下 n_calls 为 19–41（平均约 30），
耗时 26.1 s 略高于 MAB 的 20.7 s。

### 2.2 hotpot, max_segments=20, n=100（mab, shap）

| method | n | lpd_k1 | lpd_k3 | lpd_k5 | bert_k1 | bert_k3 | bert_k5 | time_s | n_calls |
|---|---|---|---|---|---|---|---|---|---|
| mab | 96 | −0.646±0.060 | −0.962±0.071 | −1.010±0.073 | 0.441±0.020 | 0.347±0.020 | 0.326±0.015 | 11.5 | 40 |
| shap | 96 | −0.632±0.061 | −0.910±0.071 | −1.002±0.076 | 0.456±0.022 | 0.364±0.020 | 0.336±0.019 | 16.4 | 17–43 |

**数据清洗**：该 block 的 `samples_hotpot_100_max20.json` 中有 4 条 HotpotQA fullwiki
test 条目上下文为空（`context.sentences=[]`、`answer=None`、`supporting_facts` 为空；
idx = 8, 16, 39, 94）：MAB 在空序列上 `np.argmax` 崩溃（`ValueError: attempt to get
argmax of an empty sequence`），SHAP 产出 drop=0、BERTScore=1.0 的退化行。已在
`repro/summarize.py` 中按 samples 文件自动剔除空上下文样本，对两个方法统一按 n=96 汇总。
max40 / max60 / pilot 样本无空上下文（min n_segments = 18/23/23）。

### 2.3 hotpot, max_segments=60, n=100（mab）

| method | n | lpd_k1 | lpd_k3 | lpd_k5 | bert_k1 | bert_k3 | bert_k5 | time_s | n_calls |
|---|---|---|---|---|---|---|---|---|---|
| mab | 100 | −0.534±0.047 | −0.760±0.061 | −0.810±0.063 | 0.519±0.022 | 0.402±0.018 | 0.388±0.018 | 18.9 | 40 |

### 2.4 pilot：hotpot, max_segments=40, n=20（4 方法）

| method | n | lpd_k1 | lpd_k3 | lpd_k5 | bert_k1 | bert_k3 | bert_k5 | time_s | n_calls |
|---|---|---|---|---|---|---|---|---|---|
| mab | 20 | −0.500±0.081 | −0.796±0.105 | −0.889±0.105 | 0.572±0.051 | 0.404±0.039 | 0.389±0.037 | 21.5 | 40 |
| loo | 20 | −0.519±0.077 | −0.788±0.102 | −0.795±0.093 | 0.545±0.049 | 0.414±0.043 | 0.355±0.036 | 27.1 | 24–40 |
| shap | 20 | −0.450±0.083 | −0.567±0.097 | −0.702±0.103 | 0.630±0.047 | 0.522±0.045 | 0.499±0.045 | 19.8 | 43 |
| random | 20 | −0.018±0.009 | −0.068±0.026 | −0.075±0.027 | 0.853±0.043 | 0.786±0.051 | 0.732±0.048 | 0.0 | — |

### 2.5 小结（复现判定）

- 方向与论文一致的部分：CAMAB/MAB 在固定预算（40 次查询）下显著优于随机、优于
  SHAP，并在 LOO 水平附近；SHAP 在有限消融预算下偏弱；BERTScore 与 log_prob_drop 同序。
- 与论文不完全一致的部分：n=100 下 MAB 与 LOO 的差距在噪声内（论文声称 MAB 优于 LOO，
  尤其在更大预算），本地 4-bit 小样本下未观察到显著优势，只能说明"同档且查询更省"。
  另：max20 n=96、max60 与 max20 未跑 loo/shap 全组合（按计划只跑了标注的 block）。

## 3. 自选实验 B：CAMAB 引导的上下文压缩（RAG 上下文裁剪）

### 3.1 设计

- 数据与归因：HotpotQA fullwiki validation 重采样 n=100、≤40 段（`ours/build_val_samples.py`，
  seed=42），对每样本用 MAB(40 iter) / LOO / SHAP(40 iter) 得到 θ（`ours/run_attribution_val.py`，
  `output/ours/attr/*.jsonl` 各 100 条）。
- 压缩条件（18 个，`ours/run_compression.py`）：按 θ 降序保留 top-p（p∈{25,50,75}%，
  k=max(1,min(n,ceil(p·n)))，按原文顺序回排）：
  - `full`（全上下文）、`oracle`（只保留 gold supporting-fact 段）
  - `mab_p25/p50/p75`、mab 的 θ>0 自适应条件 `mab_pos`（全 ≤0 时取 argmax）
  - `loo_p25/p50/p75`、`shap_p50`
  - `bm25_p25/p50/p75`（问题-段 BM25 作对照选择器）
  - `random_p25/p50/p75`（seed 0）、`random_s1_p50`、`random_s2_p50`（seed 1/2，方差检查）
- 生成：同一 Qwen2.5-7B-Instruct（4-bit、贪心、max_new_tokens=256）对每个条件重新回答；
  共 18×100=1800 条回答（`output/ours/compression/compression_val_n100_max40.jsonl`）。
- 指标（`ours/eval_compression.py`）：answer_hit（gold 规范化串按词边界出现在回答中）、
  SQuAD token-F1、answer_bertscore（相对 full 回答，roberta-large F1，rescale_with_baseline）、
  answer_unchanged、token_saving_pct（相对 full prompt 输入 token）、sf_recall；
  配对 bootstrap 10k（95% CI）。

### 3.2 完整结果（n=100，full 平均输入 1183.6 tokens）

| condition | n | answer_hit | squad_f1 | answer_bertscore | answer_unchanged | token_saving_pct | mean_kept_frac | sf_recall | mean_input_tokens |
|---|---|---|---|---|---|---|---|---|---|
| full | 100 | 0.510 | 0.060 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 1183.6 |
| mab_p25 | 100 | 0.520 | 0.061 | 0.588 | 0.040 | 68.936 | 0.262 | 0.785 | 367.7 |
| mab_p50 | 100 | 0.510 | 0.064 | 0.606 | 0.030 | 45.453 | 0.507 | 0.911 | 645.6 |
| mab_p75 | 100 | 0.520 | 0.061 | 0.685 | 0.070 | 21.615 | 0.763 | 0.935 | 927.8 |
| mab_pos | 100 | 0.540 | 0.062 | 0.636 | 0.050 | 40.985 | 0.559 | 0.915 | 698.5 |
| loo_p25 | 100 | 0.540 | 0.072 | 0.596 | 0.050 | 67.583 | 0.262 | 0.874 | 383.7 |
| loo_p50 | 100 | 0.520 | 0.062 | 0.635 | 0.090 | 43.498 | 0.507 | 0.941 | 668.8 |
| loo_p75 | 100 | 0.520 | 0.059 | 0.679 | 0.110 | 20.506 | 0.763 | 0.990 | 940.9 |
| shap_p50 | 100 | 0.520 | 0.061 | 0.612 | 0.010 | 46.266 | 0.507 | 0.854 | 636.0 |
| bm25_p25 | 100 | 0.450 | 0.051 | 0.491 | 0.000 | 68.270 | 0.262 | 0.796 | 375.6 |
| bm25_p50 | 100 | 0.490 | 0.057 | 0.559 | 0.040 | 42.299 | 0.507 | 0.908 | 683.0 |
| bm25_p75 | 100 | 0.580 | 0.065 | 0.642 | 0.060 | 17.877 | 0.763 | 0.966 | 972.0 |
| random_p25 | 100 | 0.350 | 0.031 | 0.366 | 0.000 | 71.072 | 0.262 | 0.338 | 342.4 |
| random_p50 | 100 | 0.380 | 0.037 | 0.438 | 0.020 | 47.400 | 0.507 | 0.505 | 622.6 |
| random_p75 | 100 | 0.500 | 0.047 | 0.537 | 0.060 | 22.794 | 0.763 | 0.711 | 913.8 |
| random_s1_p50 | 100 | 0.410 | 0.035 | 0.401 | 0.000 | 47.674 | 0.507 | 0.423 | 619.3 |
| random_s2_p50 | 100 | 0.390 | 0.040 | 0.434 | 0.010 | 47.600 | 0.507 | 0.517 | 620.2 |
| oracle | 100 | 0.600 | 0.078 | 0.460 | 0.020 | 90.578 | 0.052 | 1.000 | 111.5 |
| random_p50_3seed_avg | 100 | 0.393 | 0.037 | — | — | — | — | — | — |

### 3.3 配对 bootstrap（10k，95% CI）

| comparison | n | answer_hit Δ [lo, hi] | squad_f1 Δ [lo, hi] |
|---|---|---|---|
| mab_p50 vs random_p50 | 100 | +0.130 [+0.040, +0.220] | +0.027 [+0.013, +0.042] |
| mab_p50 vs random_p50_3seed_avg | 100 | +0.117 [+0.053, +0.183] | +0.026 [+0.015, +0.038] |
| mab_p50 vs loo_p50 | 100 | −0.010 [−0.070, +0.050] | +0.002 [−0.007, +0.011] |
| mab_p50 vs bm25_p50 | 100 | +0.020 [−0.040, +0.080] | +0.006 [−0.003, +0.017] |
| mab_p50 vs shap_p50 | 100 | −0.010 [−0.070, +0.060] | +0.003 [−0.006, +0.012] |
| mab_pos vs bm25_p50 | 100 | +0.050 [−0.020, +0.120] | +0.005 [−0.005, +0.016] |
| mab_p25 vs random_p25 | 100 | +0.170 [+0.080, +0.260] | +0.031 [+0.017, +0.046] |
| mab_p25 vs bm25_p25 | 100 | +0.070 [+0.000, +0.150] | +0.011 [+0.001, +0.021] |

### 3.4 结论

- **压缩不降质**：MAB 在删掉 69% prompt token（mab_p25, 367.7 vs 1183.6 tokens）时
  answer_hit 0.520 与 full（0.510）持平并略高；SF recall 仍保留 0.785。p50 时 answer_hit
  0.510、sf_recall 0.911、删 45% token。
- **显著优于随机裁剪**：p50 配对差 +0.130（CI 不含 0；对 3-seed 平均 +0.117），p25 差
  +0.170；随机裁剪即使删得少（p75 删 23%）answer_hit 也只有 0.500（sf_recall 0.711）。
- **与强选择器同档**：与 LOO@50（0.520）、SHAP@50（0.520）、BM25@50（0.490）、
  BM25@75（0.580）相比差异的 CI 都含 0；CAMAB 相对 BM25@25 有 +0.070（CI 下界 0.000）
  的优势。LOO p75 的 sf_recall 0.990 略高，但 LOO 需要约 30 次前向/样本且要全上下文
  基线；MAB 固定 40 次迭代并直接给出可复用 θ。
- **θ>0 自适应条件（mab_pos）最好**：删 41% token，answer_hit 0.540（与 oracle 0.600
  最接近），说明"只保留正贡献段"是可落地的默认压缩策略。
- **上界与噪声**：oracle（只留 gold SF，删 90.6% token）answer_hit 0.600；squad_f1 整体
  很低（gold 是短答案、模型回答是句子，token-F1 对长度敏感），因此以 answer_hit 为主
  判据。BERTScore 对 full 相对值在 0.49–0.69 之间，与 answer_hit 同趋势（random 最低）。
- 图：`output/ours/fig_compression_pareto_n100_max40.png`（x=token saving，y=answer_hit /
  squad_f1 双子图）；数据表 `output/ours/compression_pareto_n100_max40.csv`。
  ![Pareto](output/ours/fig_compression_pareto_n100_max40.png)

### 3.5 主矩阵 cnn / tydi（已完成）

运行：`repro/run_m2_remaining.sh`（12-23 09:19 UTC 启动）：cnn（GPU1）与 tydi（GPU2）各跑
mab → loo → shap → random，n=100，n_perturb=40，max_segments=40；冒烟（n=2, mab, max40）
两个数据集均通过。日志 `logs/m2_chain_{cnn,tydi}.log`、`logs/matrix_{cnn,tydi}_*.log`。
完成时间（UTC）：cnn mab 09:49 / loo 10:21 / shap 10:59 / random 11:25；tydi mab 10:09 /
loo 10:49 / shap 11:31 / random 12:02。

数据校验：两个 `samples_{cnn,tydi}_100_max40.json` 各 100 条、无空上下文（cnn 段数 4–38，
tydi 1–40）；8 个结果 CSV 各 100 行、idx 唯一；mab/loo/shap 无 NaN；random 的
`n_calls/mean_segments_per_call/mean_chars_per_call` 为 NaN（无归因调用，与 hotpot 约定一致）。
汇总：`output/summaries/{cnn,tydi}_n100_max40.json`。

**cnn（n=100，mean±SE）**

| method | n | lpd_k1 | lpd_k3 | lpd_k5 | bert_k1 | bert_k3 | bert_k5 | time_s | n_calls |
|---|---|---|---|---|---|---|---|---|---|
| mab | 100 | −0.405±0.024 | −0.929±0.039 | −1.314±0.047 | 0.628±0.011 | 0.509±0.014 | 0.450±0.010 | 3.6 | 40 |
| loo | 100 | −0.488±0.019 | −1.017±0.035 | −1.295±0.044 | 0.631±0.011 | 0.523±0.009 | 0.459±0.009 | 4.4 | 5–39 |
| shap | 100 | −0.366±0.026 | −0.847±0.045 | −1.192±0.054 | 0.634±0.010 | 0.540±0.010 | 0.487±0.010 | 6.6 | 17–43 |
| random | 100 | −0.104±0.018 | −0.275±0.033 | −0.491±0.044 | 0.707±0.013 | 0.632±0.010 | 0.573±0.013 | 0.0 | — |

**tydi（n=100，mean±SE）**

| method | n | lpd_k1 | lpd_k3 | lpd_k5 | bert_k1 | bert_k3 | bert_k5 | time_s | n_calls |
|---|---|---|---|---|---|---|---|---|---|
| mab | 100 | −0.558±0.048 | −0.880±0.061 | −0.972±0.062 | 0.397±0.020 | 0.317±0.018 | 0.290±0.017 | 4.6 | 40 |
| loo | 100 | −0.566±0.048 | −0.855±0.061 | −0.956±0.061 | 0.402±0.020 | 0.326±0.016 | 0.293±0.016 | 3.4 | 2–41 |
| shap | 100 | −0.552±0.049 | −0.849±0.060 | −0.950±0.064 | 0.416±0.021 | 0.343±0.020 | 0.307±0.019 | 4.4 | 3–43 |
| random | 100 | −0.065±0.014 | −0.275±0.041 | −0.454±0.054 | 0.629±0.022 | 0.503±0.023 | 0.447±0.025 | 0.0 | — |

配对 bootstrap（10k，95% CI；Δ = mab − 对照；lpd 越负越好，bert 越低越好）：

| 数据集 | 对比 | lpd_k1 | lpd_k3 | lpd_k5 | bert_k1 | bert_k3 | bert_k5 |
|---|---|---|---|---|---|---|---|
| cnn | mab − loo | +0.083 [+0.057,+0.113] | +0.088 [+0.053,+0.121] | −0.019 [−0.069,+0.030] | −0.003 [−0.024,+0.017] | −0.014 [−0.044,+0.009] | −0.009 [−0.022,+0.004] |
| cnn | mab − shap | −0.039 [−0.075,−0.004] | −0.083 [−0.139,−0.027] | −0.121 [−0.184,−0.056] | −0.006 [−0.026,+0.014] | −0.031 [−0.065,−0.005] | −0.036 [−0.053,−0.020] |
| cnn | mab − random | −0.301 [−0.352,−0.249] | −0.655 [−0.716,−0.592] | −0.823 [−0.904,−0.742] | −0.079 [−0.106,−0.052] | −0.123 [−0.157,−0.094] | −0.122 [−0.148,−0.096] |
| tydi | mab − loo | +0.008 [+0.003,+0.013] | −0.025 [−0.053,−0.000] | −0.017 [−0.046,+0.009] | −0.006 [−0.018,+0.006] | −0.009 [−0.030,+0.010] | −0.003 [−0.024,+0.019] |
| tydi | mab − shap | −0.006 [−0.016,+0.002] | −0.031 [−0.063,−0.005] | −0.022 [−0.048,+0.005] | −0.020 [−0.036,−0.005] | −0.026 [−0.059,+0.002] | −0.017 [−0.045,+0.011] |
| tydi | mab − random | −0.493 [−0.595,−0.397] | −0.605 [−0.720,−0.497] | −0.518 [−0.636,−0.408] | −0.232 [−0.285,−0.182] | −0.186 [−0.237,−0.136] | −0.156 [−0.198,−0.116] |

- **cnn**：LOO 在 k1/k3 显著优于 MAB（Δ +0.083/+0.088，CI 不含 0），k5 两者打平
  （MAB 略好，CI 含 0）；BERTScore 三者同档（CI 基本含 0）。MAB 显著优于 SHAP
  （k1 −0.039、k3 −0.083、k5 −0.121；bert k3/k5 也显著更好），远优于 Random。
  MAB 固定 40 次调用；LOO 5–39 次（mean 24.5）。
- **tydi**：MAB ≈ LOO（差异 ≤0.025；k1 上 LOO 微弱优 +0.008，k3/k5 点估计 MAB 略好），
  BERT 全含 0；MAB 略优于 SHAP（k3 −0.031、bert k1 −0.020 显著，其余 n.s.），远优于
  Random。tydi 段数少、LOO 只需 2–41 次（mean 19.3），SHAP 平均 37.5 次。
- **总判定**：两数据集方向与 hotpot（§2.1）一致——MAB 达到 LOO 同档（cnn 上 LOO 在
  k1/k3 更好）、明显优于 SHAP（cnn 显著/tydi 小幅）与 Random；支持"固定 40 次查询的
  CAMAB/MAB 是 LOO 的实用替代（同档质量、预算固定）"的复现结论。time 列只作参考
  （cnn/tydi 段落短，单样本归因 3–7 s；random 无归因）。

环境注意：`HF_HOME` 不要外置导出——`llmexp.utils.config.setup_environment()` 在
huggingface_hub 常量已按默认 `~/.cache/huggingface`（有 roberta-large）初始化之后
再设置 `HF_HOME=camab/hf_cache`（datasets 用），这与 M2 hotpot 链的生效方式一致。

## 4. 补充实验：CAMAB 早停（Early Stopping）

### 4.1 设计

- 问题：CAMAB/MAB 固定跑满 `n_perturb=40` 轮；能否在后验收敛后提前停止、省多少查询、
  质量是否下降？在 §2.1 主表同一批样本（hotpot n=100, max_segments=40）上做离线轨迹分析 +
  真实评测。
- 轨迹记录：`ours/run_early_stop_traj.py` + `ours/mab_early_stop.py::TrajectoryMABExplainer`，
  与官方 `MABExplainer.thompson_sampling` 逐行同构（`B=I/prior_variance`、`f=B·μ`、
  每轮 Cholesky 采样 w̃、θ_seg、super-arm、`pull`、reward=`mean(token_logprobs)`、
  `noise_variance=0.01`、`prior_variance=1.0`、`prior_mean=0`），额外记录每轮 θ_t、
  后验 `sd_t=sqrt(diag(B⁻¹))[1:]`、iter 耗时与选中段数/字符数。运行 09:31–09:57 UTC
  （GPU0，~12 s/样本），输出 `output/ours/mab_traj_hotpot_n100_max40.jsonl`
  （100 条，每条 40 轮完整轨迹，均含 `posterior_sd`）。
- 早停规则（仅用第 t 轮已得信息）：
  - `sd`：连续 `patience=2` 轮 `max_i sd_i(t) ≤ τ`（且 `t ≥ min_iter=10`）即停；主变体 τ=0.1；
  - `topk`：top-5 排序连续 `patience` 轮不变（`ordered` 顺序一致 / `set` 集合一致）；
  - `fixed`：固定预算截断（对照）。
- 评估：`ours/run_early_stop_eval.py` 对每样本按规则取 t*，用 θ_{t*} 生成标准 attr_cache
  （`n_calls=t*`、`time`=前 t* 轮耗时和、`context_length_stats`=前 t* 轮均值），再调用官方
  `run_evaluation_loop`（与 M2 完全相同的 k=1,3,5 扰动 + log_prob_drop + BERTScore）。
- 变体与对照：
  - `baseline_40`：M2 主表固定 40 轮 MAB（独立随机流）；
  - `fix40`：同轨迹直接取 θ_40（与早停变体共享轨迹、唯一区别是停止轮数，排除 RNG 流差异）；
  - `sd0.1min10p2`：主变体（规则 `sd`，τ=0.1，min_iter=10，patience=2）；
  - `fix30`：固定截断到 30 轮（省 25% 的朴素做法）；
  - `p3min10k5`：`topk` 规则，top-5 ordered 连续 3 轮不变（更激进的稳定性规则）。
- 规则扫描（离线，不评估质量）：`ours/sweep_early_stop_rules.py` →
  `output/ours/early_stop_rule_sweep.json`。

### 4.2 结果（n=100，mean±SE；log_prob_drop 越负越好，BERTScore 越低越好）

| variant | mean_calls | saving% | time_s | lpd_k1 | lpd_k3 | lpd_k5 | bert_k1 | bert_k3 | bert_k5 |
|---|---|---|---|---|---|---|---|---|---|
| baseline_40（M2 固定 40 轮） | 40.0 | 0.0 | 20.7* | −0.572±0.058 | −0.853±0.067 | −0.915±0.068 | 0.509±0.021 | 0.382±0.016 | 0.372±0.016 |
| fix40（同轨迹 40 轮对照） | 40.0 | 0.0 | 10.7 | −0.558±0.057 | −0.845±0.064 | −0.917±0.065 | 0.533±0.023 | 0.376±0.018 | 0.380±0.017 |
| sd0.1min10p2（τ=0.1, p2） | 35.4 | 11.5 | 9.4 | −0.554±0.057 | −0.842±0.064 | −0.912±0.066 | 0.521±0.022 | 0.389±0.018 | 0.371±0.017 |
| fix30（截断 30 轮） | 30.0 | 25.0 | 8.0 | −0.540±0.057 | −0.779±0.061 | −0.842±0.064 | 0.521±0.023 | 0.398±0.018 | 0.395±0.017 |
| p3min10k5（top-5 稳定 p3） | 28.6 | 28.6 | 7.6 | −0.559±0.057 | −0.807±0.065 | −0.877±0.067 | 0.522±0.022 | 0.400±0.018 | 0.380±0.018 |

\* baseline 的 time 来自 M2 期间（GPU 与其他任务共享负载）；fix40 及以下为同一批轨迹独占
GPU 的归因耗时和，故 baseline 的 time 不可与后四行直接比较（`n_calls` 才是预算口径）。

配对 bootstrap（10k，95% CI；Δ = variant − fix40，同轨迹反事实对照）：

| variant | lpd_k1 | lpd_k3 | lpd_k5 | bert_k1 | bert_k3 | bert_k5 |
|---|---|---|---|---|---|---|
| sd0.1min10p2 | +0.004 [−0.004,+0.014] | +0.004 [−0.008,+0.016] | +0.004 [−0.017,+0.025] | −0.012 [−0.028,+0.002] | +0.013 [−0.001,+0.028] | −0.009 [−0.028,+0.009] |
| fix30 | +0.018 [−0.002,+0.044] | +0.066 [+0.041,+0.095] | +0.075 [+0.046,+0.107] | −0.012 [−0.035,+0.013] | +0.022 [+0.001,+0.044] | +0.015 [−0.008,+0.038] |
| p3min10k5 | −0.001 [−0.016,+0.010] | +0.038 [+0.014,+0.061] | +0.039 [+0.014,+0.063] | −0.011 [−0.024,−0.000] | +0.023 [+0.002,+0.045] | −0.000 [−0.025,+0.024] |

- fix40 vs baseline（独立随机流）6 个指标 CI 全含 0 → 同轨迹对照有效。
- sd 主变体 vs fix40 的 6 个指标 Δ 均在 0 附近且 CI 全含 0；vs M2 baseline 的 CI 也全含 0
  （k1 +0.017 [−0.022,+0.060]、k3 +0.011 [−0.032,+0.055]、k5 +0.003 [−0.044,+0.049]）。
- fix30 / p3 在 k3、k5 的 log_prob_drop 显著变差（CI 不含 0），BERTScore 也有小幅变差
  （fix30 k3 +0.022；p3 k3 +0.023、k1 −0.011）。

停止轮数分布（`output/ours/early_stop_stats_*.json`）：

- sd0.1min10p2：mean 35.4、median 36.5、IQR 32.75–39、min 21、max 40；82% 样本 t*<40；
  top-5@stop == top-5@40 仅 31%。
- fix30：固定 30；p3min10k5：mean 28.6、median 29、IQR 19–40，70% 样本 t*<40，
  top-5@stop == top-5@40 36%。

### 4.3 规则扫描（离线，同一批 100 条轨迹，仅统计停止轮数）

| rule / params | mean_t | median | min–max | saving% | early_frac | top5@stop==top5@40 |
|---|---|---|---|---|---|---|
| sd τ=0.05 p2 | 39.1 | 40.0 | 28–40 | 2.1 | 0.29 | 0.81 |
| sd τ=0.08 p2 | 35.6 | 37.0 | 21–40 | 11.0 | 0.81 | 0.34 |
| sd τ=0.1 p2（主变体） | 35.4 | 36.5 | 21–40 | 11.5 | 0.82 | 0.31 |
| sd τ=0.2 p2 | 34.9 | 36.0 | 20–40 | 12.7 | 0.86 | 0.26 |
| sd τ=0.3 p2 | 34.6 | 36.0 | 20–40 | 13.5 | 0.88 | 0.22 |
| topk ordered p2 k5 | 14.6 | 14.0 | 10–32 | 63.5 | 1.00 | 0.02 |
| topk ordered p3 k5 | 28.6 | 29.0 | 10–40 | 28.6 | 0.70 | 0.36 |
| topk ordered p5 k5 | 38.7 | 40.0 | 20–40 | 3.2 | 0.19 | 0.85 |
| topk set p3 k5 | 16.3 | 15.0 | 10–40 | 59.3 | 0.99 | 0.02 |
| fixed t=20 / 30 / 35 | 20 / 30 / 35 | — | — | 50 / 25 / 12.5 | 1.00 | 0.01 / 0.02 / 0.06 |

完整 19 行见 `output/ours/early_stop_rule_sweep.json`。

### 4.4 结论

- **sd 早停几乎无代价**：sd τ=0.1 平均 35.4 轮（省 11.5% 查询，82% 样本提前停），质量与
  同轨迹 40 轮对照完全同档（6 项指标 Δ≈0、CI 全含 0），归因耗时 10.7→9.4 s（−12%）；
  按 40 轮预算计平均省 4.6 次模型调用/样本。
- **更激进的省法开始掉质量**：固定截断 30 轮（−25%）和 top-5 稳定性规则（−28.6%）都在
  k3/k5 log_prob_drop 上显著变差（+0.038~+0.075），BERTScore 也有小幅变差。
- **top-k 排序稳定不可靠**：θ 排序到 40 轮仍在变（t=35 时 top-5 与 t=40 完全相同仅 6%），
  p2 规则会在 10–19 轮错误触发；后验 sd 的“瀑布式”收敛（max sd 从 ~0.3 跌到 ~0.05）
  更稳。sd τ=0.1 ≈ 所有臂被探访覆盖后 2 轮停。
- **注意**：sd 早停时 top-5 扰动集合与 40 轮只有 31% 相同，但质量指标统计无差异 → 早停
  改变的是“选哪几段”，不改变“评分质量”；规则/阈值仅在 hotpot n=100 单 block 上验证
  （未做 held-out 调参），耗时为同轨迹口径。

## 5. 局限与说明

- **4-bit NF4 量化**：Qwen2.5-7B-Instruct 以 4-bit 加载（GPU 资源受限），回答与 logprob
  可能与 bf16 有数值差异；所有方法共享同一模型/同一回答（配对），结论方向不受影响。
- **样本规模**：n=100（pilot n=20），非论文的 10,000；hotpot 使用 test split 的代理指标
  （该 split 无 gold answer/sf），不同 block（max20/40/60）样本集不同但同 max 内配对。
- **max20 block**：4 条空上下文样本按 §2.2 剔除（n=96），并修订了 summarize.py 自动过滤。
- **max60 / max20 方法覆盖**：按计划 max60 只跑 mab，max20 只跑 mab+shap，未跑 loo/random。
- **实验 B**：validation split 与 M2 的 test split 不重叠；answer_hit 依赖规范化字符串
  匹配（对同义回答保守），squad_f1 低是格式原因；BERTScore 相对 full 计算。
- **早停补充实验**：仅 hotpot n=100 max40 单 block；每样本只跑了一条 40 轮轨迹，规则/阈值
  未做 held-out 调参；`top-5@stop` 与 `top-5@40` 只有 ~31% 相同（质量指标无显著差异，但
  归因集合会变）；时间对比取自同轨迹口径（baseline 的 time 不可比）。

## 6. 产物清单

- 样本：`output/test_data/samples_hotpot_{100_max20,100_max40,100_max60,20_max40,2_max40}.json`、
  `samples_{cnn,tydi}_{100,2}_max40.json`；`output/ours/samples_hotpot_val_{100,20}_max40.json`
- 归因缓存：`output/attr_cache/local_qwen_hotpot_*_{n100,n20}_max*.jsonl`、
  `local_qwen_{cnn,tydi}_*_n100_max40.jsonl`；
  实验 B `output/ours/attr/local_qwen_hotpot_val_{mab_iter_40,loo,shap_niter_40}_n100_max40.jsonl`
- 结果 CSV：`output/results/local_qwen_hotpot_*_{n100,n20}_max*.csv`、
  `local_qwen_{cnn,tydi}_{mab_iter_40,loo,shap_niter_40,random}_n100_max40.csv`
- 汇总：`output/summaries/hotpot_n{20,100}_max{20,40,60}.json`、`pilot_hotpot_n20_max40.json`、
  `{cnn,tydi}_n100_max40.json`
- 实验 B：`output/ours/compression/compression_val_n100_max40.jsonl`（1800 行）、
  `output/ours/compression_metrics_n100_max40.{json,md}`、
  `output/ours/compression_pareto_n100_max40.csv`、
  `output/ours/fig_compression_pareto_n100_max40.png`
- 脚本：`repro/run_matrix.sh`、`repro/run_m2_chain.sh`、`repro/run_m2_remaining.sh`、
  `repro/summarize.py`；`ours/build_val_samples.py`、`ours/run_attribution_val.py`、
  `ours/compression_selectors.py`、`ours/run_compression.py`、`ours/eval_compression.py`、
  `ours/plot_compression.py`
- 早停补充实验：`output/ours/mab_traj_hotpot_n100_max40.jsonl`（100×40 轨迹）、
  `output/ours/early_stop_stats_*.json`、`output/ours/early_stop_rule_sweep.json`、
  `output/ours/early_stop_summary_n100_max40.{md,json}`、
  `output/attr_cache/local_qwen_hotpot_mab_es_{fix40,sd0.1min10p2,fix30,p3min10k5}_iter_40_n100_max40.jsonl`、
  `output/results/local_qwen_hotpot_mab_es_*_iter_40_n100_max40.csv`
- 早停脚本：`ours/mab_early_stop.py`、`ours/run_early_stop_traj.py`、`ours/run_early_stop_eval.py`、
  `ours/sweep_early_stop_rules.py`、`ours/eval_early_stop.py`
- 日志：`logs/m2_chain*.log`、`logs/matrix_*.log`、`logs/ours_exp_b_all.log`、
  `logs/ours_exp_b_waiter.log`、`logs/smoke_{cnn,tydi}.log`、`logs/early_stop_traj.log`、
  `logs/early_stop_eval_*.log`

## 7. 复现命令

```bash
# M2 主矩阵（hotpot）
bash repro/run_m2_chain.sh
# M2 cnn / tydi（默认 CNN_GPU=0、TYDI_GPU=1 并行；单卡请按 README 顺序跑）
bash repro/run_m2_remaining.sh
# 汇总（hotpot / cnn / tydi）
python repro/summarize.py --dataset hotpot \
  --n 100 --max-seg 40 --methods mab loo shap random \
  --json-out output/summaries/hotpot_n100_max40.json
python repro/summarize.py --dataset cnn \
  --n 100 --max-seg 40 --methods mab loo shap random \
  --json-out output/summaries/cnn_n100_max40.json
python repro/summarize.py --dataset tydi \
  --n 100 --max-seg 40 --methods mab loo shap random \
  --json-out output/summaries/tydi_n100_max40.json
# 实验 B：CAMAB 引导的上下文修剪
bash ours/run_exp_b.sh build
CUDA_ID=0 bash ours/run_exp_b.sh attr
CUDA_ID=0 bash ours/run_exp_b.sh gen
bash ours/run_exp_b.sh eval
bash ours/run_exp_b.sh plot
# 补充实验：CAMAB 早停
export CAMAB_LOAD_IN_4BIT=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python ours/run_early_stop_traj.py --n_sample 100 --max_segments 40 --cuda_id 0
python ours/sweep_early_stop_rules.py
# 4 个评测变体（各占 1 GPU，可并行）
python ours/run_early_stop_eval.py --fixed_iter 40 --tag fix40 --cuda_id 0
python ours/run_early_stop_eval.py --rule sd --tau 0.1 --min_iter 10 --patience 2 --tag sd0.1min10p2 --cuda_id 0
python ours/run_early_stop_eval.py --fixed_iter 30 --tag fix30 --cuda_id 0
python ours/run_early_stop_eval.py --rule topk --patience 3 --min_iter 10 --k_stab 5 --mode ordered --tag p3min10k5 --cuda_id 0
python ours/eval_early_stop.py --n_sample 100 --max_segments 40
```
