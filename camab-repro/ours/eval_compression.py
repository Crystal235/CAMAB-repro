"""
实验 B 评测：读 compression jsonl + validation samples，计算各条件的

  - answer_hit      : SQuAD 规范化后 gold answer 以词边界出现在回答中（主指标，二值）
  - squad_f1        : 回答 vs gold 的 token-level F1（SQuAD 风格）
  - answer_bertscore: 相对 full-context 回答的 BERTScore F1（rescale_with_baseline=True，同复现口径）
  - answer_unchanged: 规范化回答与 full-context 回答完全相同的比例
  - token_saving    : 相对 full 的平均输入 token 节省比例
  - sf_recall       : 保留段覆盖 gold supporting-fact 句的比例
  - 配对 bootstrap 95% CI（mab_p50 vs random_p50 / loo_p50 / bm25_p50 / shap_p50）

用法：
  python ours/eval_compression.py --n_sample 100
"""
import argparse
import json
import os
import re
import string
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

def normalize_answer(s):
    s = s.lower()
    s = ''.join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r'\b(a|an|the)\b', ' ', s)
    return ' '.join(s.split())


def answer_hit(pred, gold):
    p = normalize_answer(pred)
    g = normalize_answer(gold)
    if not g:
        g = gold.strip().lower()
    if not g:
        return 0.0
    return float(bool(re.search(r'(?<![a-z0-9])' + re.escape(g) + r'(?![a-z0-9])', p)))


def squad_f1(pred, gold):
    p_toks = normalize_answer(pred).split()
    g_toks = normalize_answer(gold).split()
    if not g_toks or not p_toks:
        return 0.0
    common = Counter(p_toks) & Counter(g_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(p_toks)
    recall = num_same / len(g_toks)
    return 2 * precision * recall / (precision + recall)


def paired_bootstrap(a, b, n_boot=10000, seed=0):
    """mean(a - b) 及 95% CI。"""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    d = a - b
    if len(d) == 0:
        return float('nan'), float('nan'), float('nan')
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)


def cond_sort_key(c):
    order = ['full', 'mab_p25', 'mab_p50', 'mab_p75', 'mab_pos',
             'loo_p25', 'loo_p50', 'loo_p75', 'shap_p50',
             'bm25_p25', 'bm25_p50', 'bm25_p75',
             'random_p25', 'random_p50', 'random_p75', 'random_s1_p50', 'random_s2_p50',
             'oracle']
    return (order.index(c) if c in order else 999, c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n_sample', type=int, default=100)
    ap.add_argument('--max_segments', type=int, default=40)
    ap.add_argument('--samples_path', type=str, default=None)
    ap.add_argument('--compression_path', type=str, default=None)
    ap.add_argument('--out_json', type=str, default=None)
    ap.add_argument('--out_md', type=str, default=None)
    ap.add_argument('--skip_bertscore', action='store_true')
    args = ap.parse_args()

    n = args.n_sample
    samples_path = args.samples_path or f'output/ours/samples_hotpot_val_{n}_max{args.max_segments}.json'
    comp_path = args.compression_path or f'output/ours/compression/compression_val_n{n}_max{args.max_segments}.jsonl'
    out_json = args.out_json or f'output/ours/compression_metrics_n{n}_max{args.max_segments}.json'
    out_md = args.out_md or f'output/ours/compression_metrics_n{n}_max{args.max_segments}.md'

    samples = {s['idx']: s for s in json.load(open(samples_path))}
    recs = defaultdict(dict)  # cond -> idx -> rec
    with open(comp_path) as f:
        for line in f:
            if line.strip():
                o = json.loads(line)
                recs[o['condition']][o['idx']] = o

    # full-context reference answers
    full_recs = recs.get('full', {})
    ref_answer = {i: r['answer'] for i, r in full_recs.items()}
    full_tokens = {i: r['input_tokens'] for i, r in full_recs.items()}
    mean_full_tokens = float(np.mean(list(full_tokens.values()))) if full_tokens else float('nan')

    # BERTScore（懒加载）
    scorer = None
    if not args.skip_bertscore:
        from llmexp.utils.evaluation import EvalMetric
        scorer = EvalMetric().bert_scorer

    metrics = {}
    for cond in sorted(recs.keys(), key=cond_sort_key):
        by_idx = recs[cond]
        idxs = sorted(by_idx.keys())
        if not idxs:
            continue
        hits, f1s, unch, toks, sfrec, nb = [], [], [], [], [], []
        cands, refs = [], []
        for i in idxs:
            r = by_idx[i]
            s = samples[i]
            gold = s.get('answer', '')
            hits.append(answer_hit(r['answer'], gold))
            f1s.append(squad_f1(r['answer'], gold))
            toks.append(r['input_tokens'])
            if r['n_sf'] > 0:
                sfrec.append(r['n_sf_kept'] / r['n_sf'])
            if i in ref_answer:
                unch.append(float(normalize_answer(r['answer']) == normalize_answer(ref_answer[i])))
            if scorer is not None and i in ref_answer:
                cands.append(r['answer'])
                refs.append(ref_answer[i])
        bs = float('nan')
        if scorer is not None and cands:
            _, _, F1 = scorer.score(cands, refs)
            bs = float(F1.mean().item())
        mean_tok = float(np.mean(toks))
        metrics[cond] = {
            'n': len(idxs),
            'answer_hit': float(np.mean(hits)),
            'squad_f1': float(np.mean(f1s)),
            'answer_bertscore': bs,
            'answer_unchanged': float(np.mean(unch)) if unch else float('nan'),
            'mean_input_tokens': mean_tok,
            'token_saving_pct': float(100.0 * (1.0 - mean_tok / mean_full_tokens)) if mean_full_tokens else float('nan'),
            'mean_kept_frac': float(np.mean([by_idx[i]['n_kept'] / by_idx[i]['n_segments'] for i in idxs])),
            'sf_recall': float(np.mean(sfrec)) if sfrec else float('nan'),
            'answer_hit_by_idx': {str(i): h for i, h in zip(idxs, hits)},
            'squad_f1_by_idx': {str(i): f for i, f in zip(idxs, f1s)},
        }

    # 配对 bootstrap：主对比（p50 预算，同 idx 交集）
    comparisons = {}
    pairs = [('mab_p50', 'random_p50'), ('mab_p50', 'random_p50_3seed_avg'),
             ('mab_p50', 'loo_p50'), ('mab_p50', 'bm25_p50'), ('mab_p50', 'shap_p50'),
             ('mab_pos', 'bm25_p50'), ('mab_p25', 'random_p25'), ('mab_p25', 'bm25_p25')]

    # 3-seed random p50 average (per-idx mean of available seeds)
    rand_seeds = [c for c in ('random_p50', 'random_s1_p50', 'random_s2_p50') if c in metrics]
    if len(rand_seeds) >= 2:
        common = set.intersection(*[set(int(k) for k in metrics[c]['answer_hit_by_idx']) for c in rand_seeds])
        ah_avg = {i: float(np.mean([metrics[c]['answer_hit_by_idx'][str(i)] for c in rand_seeds])) for i in common}
        f1_avg = {i: float(np.mean([metrics[c]['squad_f1_by_idx'][str(i)] for c in rand_seeds])) for i in common}
        metrics['random_p50_3seed_avg'] = {
            'n': len(common),
            'answer_hit': float(np.mean(list(ah_avg.values()))),
            'squad_f1': float(np.mean(list(f1_avg.values()))),
            'seeds': rand_seeds,
            'answer_hit_by_idx': {str(i): v for i, v in ah_avg.items()},
            'squad_f1_by_idx': {str(i): v for i, v in f1_avg.items()},
        }

    for a, b in pairs:
        if a not in metrics or b not in metrics:
            continue
        ah_a, ah_b = metrics[a]['answer_hit_by_idx'], metrics[b]['answer_hit_by_idx']
        f1_a, f1_b = metrics[a]['squad_f1_by_idx'], metrics[b]['squad_f1_by_idx']
        common = sorted(set(int(k) for k in ah_a) & set(int(k) for k in ah_b))
        if not common:
            continue
        ah_diff = paired_bootstrap([ah_a[str(i)] for i in common], [ah_b[str(i)] for i in common])
        f1_diff = paired_bootstrap([f1_a[str(i)] for i in common], [f1_b[str(i)] for i in common])
        comparisons[f'{a} vs {b}'] = {
            'n_pairs': len(common),
            'answer_hit_diff': {'mean': ah_diff[0], 'lo95': ah_diff[1], 'hi95': ah_diff[2]},
            'squad_f1_diff': {'mean': f1_diff[0], 'lo95': f1_diff[1], 'hi95': f1_diff[2]},
        }

    # 写 JSON（去掉 by_idx 中的大 dict 也可以保留，方便后续画图）
    out = {'n_sample': n, 'mean_full_tokens': mean_full_tokens,
           'metrics': {k: {kk: vv for kk, vv in v.items() if not kk.endswith('_by_idx')}
                       for k, v in metrics.items()},
           'comparisons': comparisons,
           'by_idx': {k: {kk: v[kk] for kk in v if kk.endswith('_by_idx')} for k, v in metrics.items()}}
    os.makedirs(os.path.dirname(out_json) or '.', exist_ok=True)
    with open(out_json, 'w') as f:
        json.dump(out, f, indent=2)

    # 写 Markdown 表
    cols = ['n', 'answer_hit', 'squad_f1', 'answer_bertscore', 'answer_unchanged',
            'token_saving_pct', 'mean_kept_frac', 'sf_recall', 'mean_input_tokens']
    lines = [f'# 实验 B：上下文压缩评测（hotpot validation，n={n}，max_segments={args.max_segments}）', '',
             f'mean full-context input tokens = {mean_full_tokens:.1f}', '',
             '| condition | ' + ' | '.join(cols) + ' |',
             '|---|' + '---|' * len(cols)]
    for cond in sorted(metrics.keys(), key=cond_sort_key):
        m = metrics[cond]
        row = []
        for c in cols:
            v = m.get(c, float('nan'))
            if isinstance(v, float):
                row.append('nan' if np.isnan(v) else (f'{v:.3f}' if c not in ('mean_input_tokens',) else f'{v:.1f}'))
            else:
                row.append(str(v))
        lines.append(f'| {cond} | ' + ' | '.join(row) + ' |')

    if comparisons:
        lines += ['', '## 配对 bootstrap（10k，95% CI）', '',
                  '| comparison | n | answer_hit Δ [lo, hi] | squad_f1 Δ [lo, hi] |',
                  '|---|---|---|---|']
        for k, v in comparisons.items():
            a = v['answer_hit_diff']
            b = v['squad_f1_diff']
            lines.append(f"| {k} | {v['n_pairs']} | {a['mean']:+.3f} [{a['lo95']:+.3f}, {a['hi95']:+.3f}] | {b['mean']:+.3f} [{b['lo95']:+.3f}, {b['hi95']:+.3f}] |")
    with open(out_md, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print(f'\nsaved {out_json}\nsaved {out_md}')


if __name__ == '__main__':
    main()
