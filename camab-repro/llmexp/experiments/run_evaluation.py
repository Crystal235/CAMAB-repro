import os
import argparse
import random
import numpy as np
import sys
import warnings
import logging

# Suppress warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
logging.getLogger("transformers").setLevel(logging.ERROR)

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from llmexp.utils.config import setup_environment

def main():
    parser = argparse.ArgumentParser(description='Unified Evaluation Script for LLM Explanations')
    parser.add_argument('--explainer', type=str, required=True, choices=['loo', 'mab', 'shap', 'random', 'contextcite'], help='Explanation method to use')
    parser.add_argument('--n_sample', type=int, default=10, help='Number of samples to evaluate')
    parser.add_argument('--dataset_name', type=str, default='hotpot', help='Dataset name (hotpot, cnn, tydi)')
    parser.add_argument('--model', type=str, default='llama', choices=['llama', 'qwen', "local_qwen"], help='LLM model to use')
    parser.add_argument('--n_perturb', type=int, default=40, help='Number of perturbations/iterations (for MAB and SHAP)')
    parser.add_argument('--nvar', type=float, default=0.01, help='Noise variance for MAB explainer (default: 0.01)')
    parser.add_argument('--prvar', type=float, default=1.0, help='Prior variance for MAB explainer (default: 1.0)')
    parser.add_argument('--prmean', type=float, default=0.0, help='Prior mean for MAB explainer (default: 0.0)')
    parser.add_argument('--mode', type=str, default='both', choices=['attribution', 'evaluation', 'both'], help='Execution mode')
    parser.add_argument('--max_segments', type=int, default=40, help='Filter samples by max number of segments')
    parser.add_argument('--cuda_id', type=str, default=None, help='CUDA_VISIBLE_DEVICES (overrides config)')
    parser.add_argument('--model_id', type=str, default=None,
                        help='Optional Together model id override (e.g. a dedicated-endpoint path).')
    parser.add_argument('--max_workers', type=int, default=1,
                        help='Concurrent samples dispatched through ThreadPoolExecutor in both attribution and evaluation loops.')
    parser.add_argument('--min_interval', type=float, default=0.1,
                        help='Minimum seconds between API calls in this process. 0.0 for a dedicated endpoint.')
    parser.add_argument("--local_model_path", type=str, default=os.environ.get("CAMAB_MODEL_PATH", "Qwen/Qwen2.5-7B-Instruct"),
                        help="Local HF checkpoint path or model id for --model local_qwen")
    args = parser.parse_args()

    # Setup environment variables early (before torch/models are imported)
    setup_environment(cuda_visible_devices=args.cuda_id)
    
    # Lazy imports to ensure environment variables are set before torch initialization
    from llmexp.llm.llama import LlamaModel
    from llmexp.llm.qwen import QwenModel, QwenWrapper
    from llmexp.utils.evaluation import (
        ModelAdapter, LocalModelAdapter, InstrumentedModel,
        load_and_sample_data, run_evaluation_loop,
        save_test_data, load_test_data, run_attribution_loop, infer_cache_path
    )
    from llmexp.explainer.leave_one_out import LeaveOneOutWrapper
    from llmexp.explainer.mab_explainer import MABExplainer
    from llmexp.explainer.shap import SHAPExplainer

    random.seed(42)
    np.random.seed(42)

    # 1. Load or create shared sample data to guarantee consistency across experiments
    # We include max_segments in the sample filename if provided to avoid confusion
    suffix = f"_max{args.max_segments}" if args.max_segments else ""
    samples_dir = os.path.join('output', 'test_data')
    samples_path = os.path.join(samples_dir, f'samples_{args.dataset_name}_{args.n_sample}{suffix}.json')
    
    if os.path.exists(samples_path):
        print(f"Loading shared samples from {samples_path}")
        test_data = load_test_data(samples_path)
    else:
        print(f"Creating shared samples for {args.dataset_name} (max_segments={args.max_segments})...")
        test_data = load_and_sample_data(args.dataset_name, args.n_sample, max_segments=args.max_segments)
        save_test_data(test_data, samples_path)

    # load the model (API based)
    llm_kwargs = {'min_interval': args.min_interval, 'max_workers': args.max_workers}
    if args.model == 'llama':
        llm_api = (LlamaModel(model=args.model_id, **llm_kwargs)
                   if args.model_id else LlamaModel(**llm_kwargs))
    elif args.model == 'qwen':
        llm_api = (QwenModel(model=args.model_id, **llm_kwargs)
                   if args.model_id else QwenModel(**llm_kwargs))
    elif args.model == 'local_qwen':
        llm_api = QwenWrapper(checkpoint=args.local_model_path, device="cuda")
    else:
        raise ValueError(f"Unknown model: {args.model}")

    # Use InstrumentedModel for explainers that call get_logprobs_from_segments (loo, mab, shap)
    if args.explainer in ('loo', 'mab', 'shap'):
        llm_instrumented = InstrumentedModel(llm_api)
        llm_for_adapter = llm_instrumented
    else:
        llm_instrumented = None
        llm_for_adapter = llm_api

    llm_adapter = ModelAdapter(llm_for_adapter)

    # Initialize specific explainer and output path
    results_dir = os.path.join('output', 'results')
    # Suffix for results including n_sample and max_segments
    data_suffix = f"_n{args.n_sample}"
    if args.max_segments:
        data_suffix += f"_max{args.max_segments}"

    if args.explainer == 'loo':
        explainer = LeaveOneOutWrapper(llm_for_adapter)
        def explainer_fn(segments, question, response):
            _, theta_list = explainer.attribute(segments, question, response)
            # Average across tokens (dim 0) to get per-segment importance (theta)
            return np.mean(theta_list, axis=0)
        output_path = os.path.join(results_dir, f'{args.model}_{args.dataset_name}_loo{data_suffix}.csv')

    elif args.explainer == 'mab':
        explainer = MABExplainer(llm_for_adapter)
        def explainer_fn(segments, question, response):
            _, means = explainer.thompson_sampling(
                segments=segments, 
                question=question, 
                response=response, 
                n_iter=args.n_perturb, 
                noise_variance=args.nvar,
                prior_variance=args.prvar,
                prior_mean=args.prmean,
                init_strategy="random"
            )
            return means
        
        # Add noise variance to suffix only if it's not the default value (0.01) to preserve existing file naming
        mab_suffix = ""
        if args.nvar != 0.01:
            mab_suffix += f"_nvar{args.nvar}"
        if args.prvar != 1.0:
            mab_suffix += f"_prvar{args.prvar}"
        if args.prmean != 0.0:
            mab_suffix += f"_prmean{args.prmean}"
            
        output_path = os.path.join(results_dir, f'{args.model}_{args.dataset_name}_mab_iter_{args.n_perturb}{mab_suffix}{data_suffix}.csv')

    elif args.explainer == 'shap':
        explainer = SHAPExplainer(llm_for_adapter)
        def explainer_fn(segments, question, response):
            _, attr_matrix = explainer.attribute(segments, question, response, num_ablations=args.n_perturb)
            # Average across tokens (dim 0) to get per-segment importance (theta)
            return np.mean(attr_matrix, axis=0)
        output_path = os.path.join(results_dir, f'{args.model}_{args.dataset_name}_shap_niter_{args.n_perturb}{data_suffix}.csv')

    elif args.explainer == 'random':
        # Random explainer: returns random attribution scores
        def explainer_fn(segments, question, response):
            n_segments = len(segments)
            # Return random scores between -1 and 1 (or any range)
            return np.random.uniform(-1, 1, size=n_segments)
        output_path = os.path.join(results_dir, f'{args.model}_{args.dataset_name}_random{data_suffix}.csv')

    elif args.explainer == 'contextcite':
        import torch
        from llmexp.explainer.contextcite import ContextCiteWrapper
        from llmexp.llm.llama import LlamaWrapper
        from llmexp.llm.qwen import QwenWrapper

        if torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")

        # Initialize local LLM for explanation
        access_token = os.environ.get('HUGGINGFACE_HUB_TOKEN')
        
        if args.model == "llama":
            llm_local = LlamaWrapper(device=device, access_token=access_token)
        elif args.model == "qwen":
            llm_local = QwenWrapper(device=device, access_token=access_token)
        else:
            raise ValueError(f"Unknown model: {args.model}")
        
        tokenizer = llm_local.tokenizer
        
        explainer = ContextCiteWrapper(llm_local, tokenizer, device)

        # Use LocalModelAdapter for ContextCite to avoid API calls during evaluation
        llm_adapter = LocalModelAdapter(llm_local)

        def explainer_fn(segments, question, response):
            context = " ".join(segments)
            source_type = 'sentence'
            # Note: ContextCite might re-segment the text.
            sources, theta = explainer.attribute(context, question, source_type=source_type, num_ablations=args.n_perturb)
            
            # Return both theta and the new segments (sources) used by ContextCite
            return theta, sources

        output_path = os.path.join(results_dir, f'{args.model}_{args.dataset_name}_contextcite_niter_{args.n_perturb}{data_suffix}.csv')


    # Execution based on mode
    if args.mode == 'attribution':
        # Infer cache path for manual attribution mode
        cache_path = infer_cache_path(output_path)
        run_attribution_loop(
            llm_adapter=llm_adapter,
            test_data=test_data,
            explainer_fn=explainer_fn,
            output_path=cache_path,
            llm_instrumented=llm_instrumented,
            max_workers=args.max_workers,
        )
    elif args.mode == 'evaluation':
        # Skip attribution if results already exist (handled inside run_evaluation_loop if needed,
        # but here we assume 'evaluation' mode implies we just want metrics, possibly reading from cache)
        # Actually run_evaluation_loop does both if cache is missing.
        # To strictly do evaluation, we might need a different function or assume cache exists.
        # But for now, let's keep run_evaluation_loop which handles the full pipeline intelligently.
        # If cache exists, it skips attribution.
        run_evaluation_loop(
            llm_adapter=llm_adapter,
            test_data=test_data,
            explainer_fn=explainer_fn,
            output_path=output_path,
            llm_instrumented=llm_instrumented,
            max_workers=args.max_workers,
        )
    elif args.mode == 'both':
        # Explicitly run attribution then evaluation
        cache_path = infer_cache_path(output_path)
        run_attribution_loop(
            llm_adapter=llm_adapter,
            test_data=test_data,
            explainer_fn=explainer_fn,
            output_path=cache_path,
            llm_instrumented=llm_instrumented,
            max_workers=args.max_workers,
        )
        run_evaluation_loop(
            llm_adapter=llm_adapter,
            test_data=test_data,
            explainer_fn=explainer_fn,
            output_path=output_path,
            llm_instrumented=llm_instrumented,
            max_workers=args.max_workers,
        )

if __name__ == "__main__":
    main()
