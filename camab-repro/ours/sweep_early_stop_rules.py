"""
早停实验 Step 1b：离线规则扫描。读完整轨迹 jsonl，对多种早停规则统计
停止轮数分布、节省比例、提前停止样本比例、与 40 轮 top-5 排序一致率。
不做质量评估（质量评估见 run_early_stop_eval.py）。

输出：output/ours/early_stop_rule_sweep.json

用法：
  python ours/sweep_early_stop_rules.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from ours.mab_early_stop import select_stop_iter_sd, select_stop_iter, topk_key


def summarizing(stops, items, T):
    stops = np.array(stops)
    agree = []
    for it, t in zip(items, stops):
        th = np.array(it['trajectory'])[t - 1]
        tf = np.array(it['trajectory'])[-1]
        agree.append(topk_key(th, 5) == topk_key(tf, 5))
    return dict(mean=float(stops.mean()), median=float(np.median(stops)), min=int(stops.min()),
                max=int(stops.max()), saving_pct=float(100 * (1 - stops.mean() / T)),
                early_frac=float((stops < T).mean()), top5_agree_final=float(np.mean(agree)))


def main():
    traj_path = sys.argv[1] if len(sys.argv) > 1 else 'output/ours/mab_traj_hotpot_n100_max40.jsonl'
    out_path = sys.argv[2] if len(sys.argv) > 2 else 'output/ours/early_stop_rule_sweep.json'
    items = [json.loads(l) for l in open(traj_path) if l.strip()]
    T = len(items[0]['trajectory'])
    out = {'n': len(items), 'n_iter': T, 'traj_path': traj_path, 'sd': {}, 'topk': {}, 'fixed': {}}
    for tau in [0.05, 0.08, 0.1, 0.12, 0.15, 0.2, 0.3]:
        stops = [select_stop_iter_sd(it['posterior_sd'], tau=tau, patience=2, min_iter=10) for it in items]
        out['sd'][f'tau{tau}_min10_p2'] = summarizing(stops, items, T)
    for p in [1, 2, 3, 5]:
        for mode in ['ordered', 'set']:
            stops = [select_stop_iter(it['trajectory'], patience=p, min_iter=10, k_stab=5, mode=mode) for it in items]
            out['topk'][f'p{p}_min10_k5_{mode}'] = summarizing(stops, items, T)
    for t in [20, 25, 30, 35]:
        out['fixed'][f't{t}'] = summarizing([t] * len(items), items, T)
    with open(out_path, 'w') as f:
        json.dump(out, f, indent=2)
    for grp in ['sd', 'topk', 'fixed']:
        print('==', grp)
        for k, v in out[grp].items():
            print(f"{k:24s} mean={v['mean']:5.1f} med={v['median']:4.1f} [{v['min']},{v['max']}] "
                  f"save={v['saving_pct']:4.1f}% early={v['early_frac']:.2f} top5agree={v['top5_agree_final']:.2f}")
    print(f'saved {out_path}')


if __name__ == '__main__':
    main()
