"""
实验 B 画图：上下文压缩 Pareto 曲线（x = 平均输入 token 节省 %，y = answer_hit / squad_f1）。
读 output/ours/compression_metrics_n{n}_max{max_segments}.json，输出 PNG + CSV。
"""
import argparse
import csv
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n_sample', type=int, default=100)
    ap.add_argument('--max_segments', type=int, default=40)
    ap.add_argument('--metrics_json', type=str, default=None)
    ap.add_argument('--out_png', type=str, default=None)
    ap.add_argument('--out_csv', type=str, default=None)
    args = ap.parse_args()

    n = args.n_sample
    mj = args.metrics_json or f'output/ours/compression_metrics_n{n}_max{args.max_segments}.json'
    out_png = args.out_png or f'output/ours/fig_compression_pareto_n{n}_max{args.max_segments}.png'
    out_csv = args.out_csv or f'output/ours/compression_pareto_n{n}_max{args.max_segments}.csv'

    d = json.load(open(mj))
    m = d['metrics']

    # selector -> list of (saving, hit, f1, cond)
    lines = {
        'CAMAB (mab)': ['mab_p25', 'mab_p50', 'mab_p75'],
        'LOO': ['loo_p25', 'loo_p50', 'loo_p75'],
        'BM25': ['bm25_p25', 'bm25_p50', 'bm25_p75'],
        'Random': ['random_p25', 'random_p50', 'random_p75'],
    }
    markers = {'CAMAB (mab)': 'o', 'LOO': 's', 'BM25': '^', 'Random': 'v'}
    colors = {'CAMAB (mab)': '#d62728', 'LOO': '#1f77b4', 'BM25': '#2ca02c', 'Random': '#7f7f7f'}

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, ykey, ylabel in [(axes[0], 'answer_hit', 'Answer hit (gold in answer)'),
                             (axes[1], 'squad_f1', 'SQuAD token-F1')]:
        for name, conds in lines.items():
            xs, ys = [], []
            for c in conds:
                if c in m:
                    xs.append(m[c]['token_saving_pct'])
                    ys.append(m[c][ykey])
            if not xs:
                continue
            order = sorted(range(len(xs)), key=lambda i: xs[i])
            xs = [xs[i] for i in order]
            ys = [ys[i] for i in order]
            ax.plot(xs, ys, marker=markers.get(name, 'o'), color=colors.get(name), label=name, lw=1.8, ms=6)
        # reference points
        if 'full' in m:
            ax.scatter([m['full']['token_saving_pct']], [m['full'][ykey]], marker='*', s=180,
                       color='black', zorder=5, label='Full context')
        if 'oracle' in m:
            ax.scatter([m['oracle']['token_saving_pct']], [m['oracle'][ykey]], marker='P', s=110,
                       color='#9467bd', zorder=5, label='Oracle (gold SF)')
        if 'mab_pos' in m:
            ax.scatter([m['mab_pos']['token_saving_pct']], [m['mab_pos'][ykey]], marker='D', s=70,
                       color='#ff7f0e', zorder=6, label='CAMAB $\\theta>0$')
        ax.set_xlabel('Context token saving vs. full (%)')
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(f'Experiment B: context compression on HotpotQA validation (n={n})')
    fig.tight_layout()
    fig.savefig(out_png, dpi=160)
    print(f'saved {out_png}')

    with open(out_csv, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['condition', 'n', 'answer_hit', 'squad_f1', 'answer_bertscore',
                    'answer_unchanged', 'token_saving_pct', 'mean_kept_frac', 'sf_recall',
                    'mean_input_tokens'])
        for c, v in m.items():
            w.writerow([c, v.get('n'), v.get('answer_hit'), v.get('squad_f1'),
                        v.get('answer_bertscore'), v.get('answer_unchanged'),
                        v.get('token_saving_pct'), v.get('mean_kept_frac'),
                        v.get('sf_recall'), v.get('mean_input_tokens')])
    print(f'saved {out_csv}')


if __name__ == '__main__':
    main()
