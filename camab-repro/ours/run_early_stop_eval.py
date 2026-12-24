"""
早停实验 Step 2：从轨迹 jsonl 按早停规则 (patience, min_iter, k_stab, mode) 取 theta_{t*}，
生成标准 attr_cache jsonl（n_calls=t*、time=前 t* 轮耗时、context_length_stats 为前 t* 轮均值），
并调用官方 run_evaluation_loop 用同一套评估协议（k=1,3,5 的 log_prob_drop / BERTScore）评估。

输出：
  output/attr_cache/local_qwen_hotpot_mab_es_{tag}_iter_{n_iter}_n{n}_max{m}.jsonl
  output/results/local_qwen_hotpot_mab_es_{tag}_iter_{n_iter}_n{n}_max{m}.csv
  output/ours/early_stop_stats_{tag}.json

用法：
  CAMAB_LOAD_IN_4BIT=1 python ours/run_early_stop_eval.py --patience 5 --min_iter 10 --k_stab 5 --tag p5min10k5 --cuda_id 0
"""
import argparse
import json
import logging
import os
import sys
import warnings

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
logging.getLogger("transformers").setLevel(logging.ERROR)

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--traj', type=str, default=None)
    ap.add_argument('--n_sample', type=int, default=100)
    ap.add_argument('--max_segments', type=int, default=40)
    ap.add_argument('--rule', type=str, default='topk', choices=['topk', 'sd'],
                    help="topk: top-k 排序连续 patience 轮不变；sd: max posterior sd <= tau 连续 patience 轮")
    ap.add_argument('--patience', type=int, default=5)
    ap.add_argument('--min_iter', type=int, default=10)
    ap.add_argument('--k_stab', type=int, default=5)
    ap.add_argument('--tau', type=float, default=0.1)
    ap.add_argument('--mode', type=str, default='ordered', choices=['ordered', 'set'])
    ap.add_argument('--fixed_iter', type=int, default=None,
                    help="忽略早停规则，直接用第 t 轮 theta（用于固定预算截断对照，如 30）")
    ap.add_argument('--tag', type=str, default=None)
    ap.add_argument('--samples_path', type=str, default=None)
    ap.add_argument('--build_only', action='store_true')
    ap.add_argument('--local_model_path', type=str, default=os.environ.get('CAMAB_MODEL_PATH', 'Qwen/Qwen2.5-7B-Instruct'))
    ap.add_argument('--cuda_id', type=str, default=None)
    args = ap.parse_args()

    from llmexp.utils.config import setup_environment
    setup_environment(cuda_visible_devices=args.cuda_id)

    import numpy as np
    from llmexp.utils.evaluation import load_test_data, infer_cache_path
    from ours.mab_early_stop import select_stop_iter, topk_key, select_stop_iter_sd

    samples_path = args.samples_path or f'output/test_data/samples_hotpot_{args.n_sample}_max{args.max_segments}.json'
    traj_path = args.traj or f'output/ours/mab_traj_hotpot_n{args.n_sample}_max{args.max_segments}.jsonl'
    if args.tag:
        tag = args.tag
    elif args.fixed_iter is not None:
        tag = f'fix{args.fixed_iter}'
    elif args.rule == 'sd':
        tag = f'sd{args.tau}min{args.min_iter}p{args.patience}'
    else:
        tag = f'p{args.patience}min{args.min_iter}k{args.k_stab}{"" if args.mode == "ordered" else "_set"}'

    test_data = load_test_data(samples_path)
    traj = {}
    with open(traj_path) as f:
        for line in f:
            if line.strip():
                it = json.loads(line)
                traj[it['data']['idx']] = it
    n_iter = len(next(iter(traj.values()))['trajectory'])
    print(f'Loaded {len(traj)} trajectories (n_iter={n_iter}) from {traj_path}', flush=True)

    missing = [s['idx'] for s in test_data if s['idx'] not in traj]
    if missing:
        raise SystemExit(f'Missing trajectories for idx={missing[:10]}... ({len(missing)}), run traj stage first')

    data_suffix = f'_n{args.n_sample}_max{args.max_segments}'
    results_path = os.path.join('output', 'results',
                                f'local_qwen_hotpot_mab_es_{tag}_iter_{n_iter}{data_suffix}.csv')
    cache_path = infer_cache_path(results_path)

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    os.makedirs('output/ours', exist_ok=True)

    stops, same_as_final = [], []
    with open(cache_path, 'w') as fout:
        for sample in test_data:
            idx = sample['idx']
            it = traj[idx]
            trajectory = it['trajectory']
            if args.fixed_iter is not None:
                t_star = min(int(args.fixed_iter), n_iter)
            elif args.rule == 'sd':
                t_star = select_stop_iter_sd(it['posterior_sd'], tau=args.tau,
                                             patience=args.patience, min_iter=args.min_iter)
            else:
                t_star = select_stop_iter(trajectory, patience=args.patience, min_iter=args.min_iter,
                                          k_stab=args.k_stab, mode=args.mode)
            theta = trajectory[t_star - 1]
            iter_calls = it['iter_calls'][:t_star]
            iter_times = it['iter_times'][:t_star]
            stats = {
                'n_calls': t_star,
                'mean_segments': sum(c[0] for c in iter_calls) / t_star,
                'mean_chars': sum(c[1] for c in iter_calls) / t_star,
            }
            item = {
                'data': sample,
                'response': it['response'],
                'theta': theta,
                'time': float(sum(iter_times)),
                'context_length_stats': stats,
                'early_stop': {'t_star': t_star, 'n_iter': n_iter, 'rule': args.rule,
                               'patience': args.patience, 'min_iter': args.min_iter,
                               'k_stab': args.k_stab, 'mode': args.mode, 'tau': args.tau,
                               'fixed_iter': args.fixed_iter},
            }
            fout.write(json.dumps(item) + '\n')
            stops.append(t_star)
            same_as_final.append(topk_key(theta, args.k_stab) == topk_key(trajectory[-1], args.k_stab))

    stops_arr = np.array(stops, dtype=float)
    stats = {
        'tag': tag, 'n': len(stops), 'n_iter': n_iter, 'rule': args.rule,
        'patience': args.patience, 'min_iter': args.min_iter, 'k_stab': args.k_stab, 'mode': args.mode,
        'tau': args.tau, 'fixed_iter': args.fixed_iter,
        'stop_iters_by_idx': {str(s['idx']): int(t) for s, t in zip(test_data, stops)},
        'stop_mean': float(stops_arr.mean()),
        'stop_median': float(np.median(stops_arr)),
        'stop_min': int(stops_arr.min()), 'stop_max': int(stops_arr.max()),
        'stop_q25': float(np.percentile(stops_arr, 25)),
        'stop_q75': float(np.percentile(stops_arr, 75)),
        'saving_pct': float(100.0 * (1.0 - stops_arr.mean() / n_iter)),
        'frac_stopped_early': float((stops_arr < n_iter).mean()),
        'topk_at_stop_equals_at_final_frac': float(np.mean(same_as_final)),
        'cache_path': cache_path, 'results_path': results_path,
    }
    stats_path = f'output/ours/early_stop_stats_{tag}.json'
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)
    print(f'[early-stop {tag}] mean_t={stats["stop_mean"]:.2f} median={stats["stop_median"]:.1f} '
          f'saving={stats["saving_pct"]:.1f}% early_frac={stats["frac_stopped_early"]:.2f} '
          f'top5@stop==top5@final={stats["topk_at_stop_equals_at_final_frac"]:.2f}', flush=True)
    print(f'saved cache {cache_path} ({len(stops)} rows); stats {stats_path}', flush=True)

    if args.build_only:
        return

    # --- evaluate with the official evaluation loop (same protocol as M2) ---
    from llmexp.llm.qwen import QwenWrapper
    from llmexp.utils.evaluation import ModelAdapter, InstrumentedModel, run_evaluation_loop

    llm_api = QwenWrapper(checkpoint=args.local_model_path, device='cuda')
    llm_instrumented = InstrumentedModel(llm_api)
    llm_adapter = ModelAdapter(llm_instrumented)

    if os.path.exists(results_path):
        os.remove(results_path)  # no stale partial state for this variant
    run_evaluation_loop(
        llm_adapter=llm_adapter,
        output_path=results_path,
        test_data=test_data,
        explainer_fn=None,
        attribution_cache_path=cache_path,
        llm_instrumented=None,
        max_workers=1,
    )
    print(f'[done] early-stop eval -> {results_path}', flush=True)


if __name__ == '__main__':
    main()
