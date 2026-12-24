"""
实验 B：在 validation 样本上重跑 θ 归因（与复现 run_evaluation.py 的 mab / loo / shap 口径一致），
结果存到 output/ours/attr/，供上下文压缩实验消费。

- 复用 llmexp 的 MABExplainer / LeaveOneOutWrapper / SHAPExplainer / ModelAdapter / InstrumentedModel
  / run_attribution_loop，不改原始代码。
- 输出 jsonl 字段与复现 attr_cache 一致：data(含 idx/answer/supporting_facts_indices), response, theta, time, context_length_stats。
- 按 data.idx 断点续跑。

用法：
  CAMAB_LOAD_IN_4BIT=1 python ours/run_attribution_val.py --methods mab loo --n_sample 100 --cuda_id 1
"""
import argparse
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
    ap.add_argument('--methods', nargs='+', default=['mab'], choices=['mab', 'loo', 'shap'])
    ap.add_argument('--n_sample', type=int, default=100)
    ap.add_argument('--n_perturb', type=int, default=40)
    ap.add_argument('--max_segments', type=int, default=40)
    ap.add_argument('--samples_path', type=str, default=None)
    ap.add_argument('--out_dir', type=str, default='output/ours/attr')
    ap.add_argument('--local_model_path', type=str, default=os.environ.get('CAMAB_MODEL_PATH', 'Qwen/Qwen2.5-7B-Instruct'))
    ap.add_argument('--cuda_id', type=str, default=None)
    args = ap.parse_args()

    from llmexp.utils.config import setup_environment
    setup_environment(cuda_visible_devices=args.cuda_id)

    import numpy as np
    from llmexp.llm.qwen import QwenWrapper
    from llmexp.utils.evaluation import (
        ModelAdapter, InstrumentedModel, load_test_data, run_attribution_loop,
    )
    from llmexp.explainer.leave_one_out import LeaveOneOutWrapper
    from llmexp.explainer.mab_explainer import MABExplainer
    from llmexp.explainer.shap import SHAPExplainer

    samples_path = args.samples_path or f'output/ours/samples_hotpot_val_{args.n_sample}_max{args.max_segments}.json'
    test_data = load_test_data(samples_path)
    test_data = test_data[:args.n_sample]
    print(f'Loaded {len(test_data)} samples from {samples_path}', flush=True)

    llm_api = QwenWrapper(checkpoint=args.local_model_path, device='cuda')
    llm_instrumented = InstrumentedModel(llm_api)
    llm_adapter = ModelAdapter(llm_instrumented)

    os.makedirs(args.out_dir, exist_ok=True)
    data_suffix = f'_n{len(test_data)}_max{args.max_segments}'

    for method in args.methods:
        random.seed(42)
        np.random.seed(42)
        if method == 'mab':
            # 与 run_evaluation.py 一致：explainer 接收 InstrumentedModel（提供 get_logprobs_from_segments），
            # run_attribution_loop 接收 ModelAdapter（提供 get_response）。
            explainer = MABExplainer(llm_instrumented)

            def explainer_fn(segments, question, response):
                _, means = explainer.thompson_sampling(
                    segments=segments, question=question, response=response,
                    n_iter=args.n_perturb, noise_variance=0.01,
                    prior_variance=1.0, prior_mean=0.0, init_strategy='random')
                return means

            out = os.path.join(args.out_dir, f'local_qwen_hotpot_val_mab_iter_{args.n_perturb}{data_suffix}.jsonl')
        elif method == 'loo':
            explainer = LeaveOneOutWrapper(llm_instrumented)

            def explainer_fn(segments, question, response):
                _, theta_list = explainer.attribute(segments, question, response)
                return np.mean(theta_list, axis=0)

            out = os.path.join(args.out_dir, f'local_qwen_hotpot_val_loo{data_suffix}.jsonl')
        else:  # shap
            explainer = SHAPExplainer(llm_instrumented)

            def explainer_fn(segments, question, response):
                _, attr_matrix = explainer.attribute(segments, question, response, num_ablations=args.n_perturb)
                return np.mean(attr_matrix, axis=0)

            out = os.path.join(args.out_dir, f'local_qwen_hotpot_val_shap_niter_{args.n_perturb}{data_suffix}.jsonl')

        print(f'=== {method} -> {out} ===', flush=True)
        run_attribution_loop(
            llm_adapter=llm_adapter,
            test_data=test_data,
            explainer_fn=explainer_fn,
            output_path=out,
            llm_instrumented=llm_instrumented,
            max_workers=1,
        )
        print(f'[done] {method}', flush=True)


if __name__ == '__main__':
    main()
