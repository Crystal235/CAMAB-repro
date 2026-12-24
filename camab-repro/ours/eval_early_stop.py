"""
早停实验 Step 3：对比固定 40 轮 MAB 基线 vs 各早停变体的质量指标与查询数。
读 output/results/local_qwen_hotpot_mab_iter_40_n100_max40.csv 与
output/results/local_qwen_hotpot_mab_es_*_iter_40_n100_max40.csv，
输出 output/ours/early_stop_summary_n100_max40.{md,json}（含配对 bootstrap 95% CI）。

用法：
  python ours/eval_early_stop.py --n_sample 100 --max_segments 40
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

METRIC_COLS = ['log_prob_drop_k1', 'log_prob_drop_k3', 'log_prob_drop_k5',
               'bertscore_k1', 'bertscore_k3', 'bertscore_k5']


def paired_bootstrap(a, b, n_boot=10000, seed=0):
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = len(a)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    d = (a - b)[idx].mean(axis=1)
    return float(d.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n_sample', type=int, default=100)
    ap.add_argument('--max_segments', type=int, default=40)
    ap.add_argument('--baseline', type=str, default=None)
    ap.add_argument('--results_dir', type=str, default='output/results')
    ap.add_argument('--json_out', type=str, default=None)
    ap.add_argument('--md_out', type=str, default=None)
    args = ap.parse_args()

    n, m = args.n_sample, args.max_segments
    base_path = args.baseline or os.path.join(args.results_dir, f'local_qwen_hotpot_mab_iter_40_n{n}_max{m}.csv')
    if not os.path.exists(base_path):
        raise SystemExit(f'baseline not found: {base_path}')
    base = pd.read_csv(base_path).set_index('idx').sort_index()

    var_paths = sorted(glob.glob(os.path.join(
        args.results_dir, f'local_qwen_hotpot_mab_es_*_iter_40_n{n}_max{m}.csv')))
    variants = []
    for p in var_paths:
        df = pd.read_csv(p).set_index('idx').sort_index()
        tag = os.path.basename(p).replace('local_qwen_hotpot_mab_es_', '').replace(f'_iter_40_n{n}_max{m}.csv', '')
        variants.append((tag, p, df))

    lines = [f'# CAMAB 早停补充实验（hotpot, n={n}, max_segments={m}, max_iter=40）', '']
    out = {'n': n, 'max_segments': m, 'baseline': {'file': base_path, 'n': int(len(base))}, 'variants': {}}

    def row(name, df):
        n_calls = df['n_calls'].mean() if 'n_calls' in df else np.nan
        t = df['time'].mean() if 'time' in df else np.nan
        vals = [name, str(len(df)), f'{n_calls:.1f}', f'{100*(1-n_calls/40.0):.1f}', f'{t:.1f}']
        for c in METRIC_COLS:
            v = df[c]
            vals.append(f'{v.mean():+.3f}±{v.sem(ddof=1):.3f}' if c.startswith('log_prob') else f'{v.mean():.3f}±{v.sem(ddof=1):.3f}')
        return '| ' + ' | '.join(vals) + ' |'

    hdr = ['variant', 'n', 'mean_calls', 'saving%', 'time_s'] + \
          ['lpd_k1', 'lpd_k3', 'lpd_k5', 'bert_k1', 'bert_k3', 'bert_k5']
    lines += ['## 汇总（mean±SE）', '', '| ' + ' | '.join(hdr) + ' |', '|' + '|'.join(['---'] * len(hdr)) + '|',
              row('baseline_40', base)]
    out['baseline']['row'] = {'n': int(len(base)), 'n_calls_mean': float(base['n_calls'].mean()),
                              'time_mean': float(base['time'].mean()),
                              **{c: {'mean': float(base[c].mean()), 'se': float(base[c].sem(ddof=1))} for c in METRIC_COLS}}
    for tag, p, df in variants:
        lines.append(row(tag, df))
        out['variants'][tag] = {'file': p, 'n': int(len(df)), 'n_calls_mean': float(df['n_calls'].mean()),
                                'saving_pct': float(100 * (1 - df['n_calls'].mean() / 40.0)),
                                'time_mean': float(df['time'].mean()),
                                **{c: {'mean': float(df[c].mean()), 'se': float(df[c].sem(ddof=1))} for c in METRIC_COLS}}
        # 加载 stats json 摘要
        sj = f'output/ours/early_stop_stats_{tag}.json'
        if os.path.exists(sj):
            sj_d = json.load(open(sj))
            out['variants'][tag]['stats'] = {k: sj_d[k] for k in
                                             ['patience', 'min_iter', 'k_stab', 'mode', 'stop_mean', 'stop_median',
                                              'stop_min', 'stop_max', 'stop_q25', 'stop_q75', 'saving_pct',
                                              'frac_stopped_early', 'topk_at_stop_equals_at_final_frac']}

    lines += ['', '## 配对 bootstrap：variant − baseline（同 idx 配对，10k 次，95% CI）', '',
              '| variant | ' + ' | '.join(METRIC_COLS) + ' |', '|---|' + '|'.join(['---'] * len(METRIC_COLS)) + '|']
    for tag, p, df in variants:
        common = base.index.intersection(df.index)
        cells = []
        out['variants'][tag]['diff_vs_baseline'] = {}
        for j, c in enumerate(METRIC_COLS):
            a = df.loc[common, c].to_numpy()
            b = base.loc[common, c].to_numpy()
            d, lo, hi = paired_bootstrap(a, b, seed=j)
            cells.append(f'{d:+.3f} [{lo:+.3f}, {hi:+.3f}]')
            out['variants'][tag]['diff_vs_baseline'][c] = {'delta': d, 'ci_lo': lo, 'ci_hi': hi, 'n': int(len(common))}
        lines.append(f'| {tag} | ' + ' | '.join(cells) + ' |')

    # 同轨迹对照：所有早停变体 vs fix40（同一轨迹只改停止轮数，排除 RNG 差异）
    by_tag = {tag: df for tag, p, df in variants}
    if 'fix40' in by_tag:
        ctrl = by_tag['fix40']
        lines += ['', '## 配对 bootstrap：variant − fix40（同轨迹 40 轮对照，10k 次，95% CI）', '',
                  '| variant | ' + ' | '.join(METRIC_COLS) + ' |', '|---|' + '|'.join(['---'] * len(METRIC_COLS)) + '|']
        for tag, p, df in variants:
            if tag == 'fix40':
                continue
            common = ctrl.index.intersection(df.index)
            cells = []
            out['variants'][tag]['diff_vs_fix40'] = {}
            for j, c in enumerate(METRIC_COLS):
                a = df.loc[common, c].to_numpy()
                b = ctrl.loc[common, c].to_numpy()
                d, lo, hi = paired_bootstrap(a, b, seed=j)
                cells.append(f'{d:+.3f} [{lo:+.3f}, {hi:+.3f}]')
                out['variants'][tag]['diff_vs_fix40'][c] = {'delta': d, 'ci_lo': lo, 'ci_hi': hi, 'n': int(len(common))}
            lines.append(f'| {tag} | ' + ' | '.join(cells) + ' |')

    # 规则扫描（离线，来自 analyze 脚本产出的 early_stop_rule_sweep.json）
    sweep_path = 'output/ours/early_stop_rule_sweep.json'
    if os.path.exists(sweep_path):
        sw = json.load(open(sweep_path))
        lines += ['', '## 规则扫描（离线，同一批 100 条轨迹；仅停止轮数统计，未评估质量）', '',
                  '| rule / params | mean_t | median | min–max | saving% | early_frac | top5@stop==top5@40 |',
                  '|---|---|---|---|---|---|---|']
        for grp in ['sd', 'topk', 'fixed']:
            for k, v in sw.get(grp, {}).items():
                lines.append(f"| {grp}:{k} | {v['mean']:.1f} | {v['median']:.1f} | {v['min']}–{v['max']} | "
                             f"{v['saving_pct']:.1f} | {v['early_frac']:.2f} | {v['top5_agree_final']:.2f} |")
        out['rule_sweep'] = sw

    md = '\n'.join(lines) + '\n'
    md_out = args.md_out or f'output/ours/early_stop_summary_n{n}_max{m}.md'
    json_out = args.json_out or f'output/ours/early_stop_summary_n{n}_max{m}.json'
    with open(md_out, 'w') as f:
        f.write(md)
    with open(json_out, 'w') as f:
        json.dump(out, f, indent=2)
    print(md)
    print(f'saved {md_out}')
    print(f'saved {json_out}')


if __name__ == '__main__':
    main()
