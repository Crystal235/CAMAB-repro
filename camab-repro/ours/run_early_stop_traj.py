"""
早停实验 Step 1：在 hotpot n=100 max40 样本上跑一次标准 CAMAB（LinTS, 40 轮），
记录每轮后验均值轨迹 theta_t（t=1..40）、每轮耗时与每次 pull 的段数/字符数。

输出：output/ours/mab_traj_hotpot_n100_max40.jsonl（按 data.idx 断点续跑）
每行：{data, response, theta_final, trajectory: [[...]x40], iter_times: [...],
       iter_calls: [[nseg, chars]x40], time_total}

用法：
  CAMAB_LOAD_IN_4BIT=1 python ours/run_early_stop_traj.py --n_sample 100 --max_segments 40 --cuda_id 0
"""
import argparse
import json
import logging
import os
import random
import sys
import warnings

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
logging.getLogger("transformers").setLevel(logging.ERROR)

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n_sample', type=int, default=100)
    ap.add_argument('--n_iter', type=int, default=40)
    ap.add_argument('--max_segments', type=int, default=40)
    ap.add_argument('--samples_path', type=str, default=None)
    ap.add_argument('--out', type=str, default=None)
    ap.add_argument('--local_model_path', type=str, default=os.environ.get('CAMAB_MODEL_PATH', 'Qwen/Qwen2.5-7B-Instruct'))
    ap.add_argument('--cuda_id', type=str, default=None)
    args = ap.parse_args()

    from llmexp.utils.config import setup_environment
    setup_environment(cuda_visible_devices=args.cuda_id)

    import time
    import numpy as np
    from llmexp.llm.qwen import QwenWrapper
    from llmexp.utils.evaluation import ModelAdapter, InstrumentedModel, load_test_data
    from ours.mab_early_stop import TrajectoryMABExplainer

    samples_path = args.samples_path or f'output/test_data/samples_hotpot_{args.n_sample}_max{args.max_segments}.json'
    out_path = args.out or f'output/ours/mab_traj_hotpot_n{args.n_sample}_max{args.max_segments}.jsonl'

    # 与 run_evaluation.py 相同：seed 在加载样本 / 模型之前设置
    random.seed(42)
    np.random.seed(42)

    test_data = load_test_data(samples_path)
    print(f'Loaded {len(test_data)} samples from {samples_path}', flush=True)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    done = set()
    if os.path.exists(out_path):
        with open(out_path) as f:
            for line in f:
                if line.strip():
                    try:
                        done.add(json.loads(line)['data']['idx'])
                    except Exception:
                        pass
        print(f'Found {len(done)} cached trajectory rows in {out_path}', flush=True)

    pending = [s for s in test_data if s['idx'] not in done]
    if not pending:
        print('All samples already have trajectories.', flush=True)
        return

    llm_api = QwenWrapper(checkpoint=args.local_model_path, device='cuda')
    llm_instrumented = InstrumentedModel(llm_api)
    llm_adapter = ModelAdapter(llm_instrumented)
    explainer = TrajectoryMABExplainer(llm_instrumented)

    for k, sample in enumerate(pending):
        idx = sample['idx']
        segments, question = sample['segment'], sample['question']
        t_all = time.time()
        response = llm_adapter.get_response(segments, question)
        t0 = time.time()
        _, theta_final, diag = explainer.thompson_sampling_trajectory(
            segments=segments, question=question, response=response,
            n_iter=args.n_iter, noise_variance=0.01,
            prior_variance=1.0, prior_mean=0.0,
        )
        elapsed = time.time() - t0
        item = {
            'data': sample,
            'response': response,
            'theta_final': theta_final.tolist(),
            'trajectory': diag['trajectory'].tolist(),
            'posterior_sd': diag['posterior_sd'].tolist(),
            'iter_times': diag['iter_times'],
            'iter_calls': diag['iter_calls'],
            'time_total': elapsed,
            'time_wall': time.time() - t_all,
        }
        with open(out_path, 'a') as f:
            f.write(json.dumps(item) + '\n')
        print(f'[traj {k+1}/{len(pending)}] idx={idx} n_arms={len(segments)} '
              f'time={elapsed:.1f}s total={time.time()-t_all:.1f}s', flush=True)

    print(f'Trajectories saved to {out_path}', flush=True)


if __name__ == '__main__':
    main()
