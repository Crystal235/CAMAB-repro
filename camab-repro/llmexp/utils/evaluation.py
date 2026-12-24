import torch
import numpy as np
import os
import pandas as pd
import random
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Tuple, Any, Dict, Callable, Optional

class EvalMetric:
    def __init__(self, bert_lang: str = 'en', rescale_with_baseline: bool = True):
        """
        Initialize evaluation metrics, including pre-loading models like BERTScore.
        """
        import transformers
        from bert_score import BERTScorer
        
        # Suppress transformers warnings during initialization
        original_verbosity = transformers.logging.get_verbosity()
        transformers.logging.set_verbosity_error()
        try:
            self.bert_scorer = BERTScorer(lang=bert_lang, rescale_with_baseline=rescale_with_baseline)
        finally:
            transformers.logging.set_verbosity(original_verbosity)

    def calculate_avg_log_prob_diff(self, log_prob1: torch.Tensor, log_prob2: torch.Tensor) -> float:
        """
        Calculate the average log probability difference between two log probability tensors.
        """
        if log_prob1.device != log_prob2.device:
            log_prob2 = log_prob2.to(log_prob1.device)
        
        # Flatten tensors to handle any shape (e.g., [1, N] or [N])
        diff = log_prob1.flatten() - log_prob2.flatten()
        return diff.mean().item()

    def calculate_bertscore(self, pred: str, ref: str) -> float:
        """
        Calculate BERTScore between prediction and reference strings.
        """
        _, _, F1 = self.bert_scorer.score([pred], [ref])
        return F1.item()

def get_perturbed_segments(segments: List[str], theta: np.ndarray, k: int = 3) -> List[str]:
    """
    Get perturbed segments by removing the top k segments based on theta scores.
    """
    # remove the top k segments (highest scores are removed, lowest are kept)
    non_top_k_indices = np.sort(np.argsort(theta)[:-k])
    return [segments[i] for i in non_top_k_indices]

def get_results_for_k(
    eval_metric: EvalMetric,
    llm: Any, 
    segments: List[str], 
    question: str, 
    response: str, 
    theta: np.ndarray, 
    log_likelihood: torch.Tensor, 
    response_tokens: Optional[List[str]] = None,
    k: int = 3
) -> Tuple[float, float]:
    """
    Calculate log probability drop and BERTScore for perturbed input (top k segments removed).
    """
    perturbed_segments = get_perturbed_segments(segments, theta, k=k)
    perturbed_response = llm.get_response(perturbed_segments, question)
    perturbed_log_likelihood = llm.get_log_likelihood(perturbed_segments, question, response, response_tokens=response_tokens)
    
    log_prob_drop = eval_metric.calculate_avg_log_prob_diff(perturbed_log_likelihood, log_likelihood)
    bertscore = eval_metric.calculate_bertscore(perturbed_response, response)
    return log_prob_drop, bertscore

class ModelAdapter:
    """
    Adapts the API-based LlamaModel to the interface expected by get_results_for_k.
    """
    def __init__(self, model: Any):
        self.model = model

    def get_response(self, segments: List[str], question: str) -> str:
        # API returns a completion object, we need the text
        response_obj = self.model.generate_from_segments(segments, question)
        return response_obj.text.strip()

    def get_log_likelihood(self, segments: List[str], question: str, response: str, response_tokens: Optional[List[str]] = None) -> torch.Tensor:
        # get_results_for_k expects a tensor of logprobs for the response tokens
        # API returns { 'token_logprobs': [...] }
        result = self.model.get_logprobs_from_segments(segments, question, response, response_tokens=response_tokens)
        if result and 'token_logprobs' in result:
            return torch.tensor(result['token_logprobs'])
        return torch.tensor([])

    def get_log_likelihood_with_tokens(self, segments: List[str], question: str, response: str) -> Tuple[torch.Tensor, List[str]]:
        result = self.model.get_logprobs_from_segments(segments, question, response)
        if result and 'token_logprobs' in result:
            return torch.tensor(result['token_logprobs']), result.get('tokens', [])
        return torch.tensor([]), []


class InstrumentedModel:
    """
    Wraps a model to record context length (n_segments, char_count) for each
    get_logprobs_from_segments call. Use get_context_stats_and_reset() to
    retrieve and clear the accumulated stats after each attribution.
    """
    def __init__(self, model: Any):
        self._model = model
        self._context_calls: List[Tuple[int, int]] = []  # (n_segments, char_count)

    def get_logprobs_from_segments(self, segments: List[str], question: str, response_text: str,
                                   response_tokens: Optional[List[str]] = None, **kwargs) -> dict:
        n_segments = len(segments)
        char_count = sum(len(s) for s in segments)
        self._context_calls.append((n_segments, char_count))
        return self._model.get_logprobs_from_segments(
            segments, question, response_text, response_tokens=response_tokens, **kwargs
        )

    def get_context_stats_and_reset(self) -> Optional[Dict[str, float]]:
        """Return aggregate stats for recorded calls and clear the buffer."""
        if not self._context_calls:
            return None
        n_calls = len(self._context_calls)
        seg_counts = [c[0] for c in self._context_calls]
        char_counts = [c[1] for c in self._context_calls]
        stats = {
            "n_calls": n_calls,
            "mean_segments": sum(seg_counts) / n_calls,
            "mean_chars": sum(char_counts) / n_calls,
        }
        self._context_calls.clear()
        return stats

    def __getattr__(self, name: str) -> Any:
        return getattr(self._model, name)


class LocalModelAdapter:
    """
    Adapts the local LLMWrapper to the interface expected by get_results_for_k.
    """
    def __init__(self, model: Any):
        self.model = model

    def get_response(self, segments: List[str], question: str) -> str:
        # Local model returns string directly
        return self.model.get_response(segments, question)

    def get_log_likelihood(self, segments: List[str], question: str, response: str, response_tokens: Optional[List[str]] = None) -> torch.Tensor:
        # Local model get_log_likelihood returns a mean score (scalar), but we might need token-level for consistency?
        # Actually get_results_for_k calls calculate_avg_log_prob_diff which takes tensors.
        # LLMWrapper currently has get_log_likelihood returning a mean.
        # We need to access get_response_logits or similar to get token-level logprobs if we want exact parity.
        # However, looking at LLMWrapper in smollm.py:
        # It has get_response_logits -> logits
        # It has get_log_likelihood -> mean(token_log_probs)
        
        # We need token-level log probs to match ModelAdapter's return type (torch.Tensor of logprobs).
        
        # Let's verify LLMWrapper implementation in smollm.py (assumed from context)
        # It computes token_log_probs inside get_log_likelihood but returns mean.
        # We should implement a new method here that extracts token_log_probs using the model's public methods.
        
        # Re-implementation using public methods of LLMWrapper:
        # 1. Get logits
        sentence_logits = self.model.get_response_logits(segments, question, response) # [1, seq_len, vocab]
        
        # 2. Get target ids
        response_tokens_enc = self.model.tokenizer(response, return_tensors="pt", add_special_tokens=False).to(self.model.device)
        response_ids = response_tokens_enc.input_ids # [1, seq_len]
        
        # 3. Compute log_softmax
        log_probs = torch.log_softmax(sentence_logits, dim=-1)
        
        # 4. Gather
        # Ensure shapes match (handle potential off-by-one in logits/ids if necessary, though LLMWrapper seems to handle it)
        # LLMWrapper.get_response_logits returns logits aligned with response tokens
        token_log_probs = log_probs.gather(dim=-1, index=response_ids.unsqueeze(-1)).squeeze(-1) # [1, seq_len]
        
        return token_log_probs.squeeze(0) # [seq_len]

    def get_log_likelihood_with_tokens(self, segments: List[str], question: str, response: str) -> Tuple[torch.Tensor, List[str]]:
        # Get log probs
        log_probs_tensor = self.get_log_likelihood(segments, question, response)
        
        # Get tokens strings
        # We can tokenize and convert ids to tokens
        # Note: This might not match exactly how API tokenizes if speical tokens differ, but for local it should be consistent.
        token_ids = self.model.tokenizer(response, add_special_tokens=False)['input_ids']
        tokens = self.model.tokenizer.convert_ids_to_tokens(token_ids)
        
        return log_probs_tensor, tokens

def load_and_sample_data(dataset_name: str, K: int, max_segments: int = None) -> List[Dict]:
    """
    Load and sample data from EvalDataset with optional constraints.
    """
    from llmexp.data import EvalDataset
    from tqdm import tqdm
    
    dataset = EvalDataset(dataset_name, split='test')
    total_samples = len(dataset)
    indices = list(range(total_samples))
    random.shuffle(indices)
    
    test_data = []
    
    # Progress bar showing:
    # 1. Total samples found (n) vs Target (K)
    # 2. Current sample index being checked
    # 3. Acceptance rate info implicitly
    pbar = tqdm(total=K, desc=f"Sampling (max_segs={max_segments})")
    
    processed_count = 0
    for idx in indices:
        processed_count += 1
        data = dataset[idx]
        
        # Update description with stats
        pbar.set_description(
            f"Sampling | Found: {len(test_data)}/{K} | "
            f"Checked: {processed_count}/{total_samples}"
        )
        
        if max_segments and len(data['segment']) > max_segments:
            continue
            
        test_data.append(data)
        pbar.update(1)
        
        if len(test_data) == K:
            break
            
    pbar.close()
            
    if len(test_data) < K:
        print(f"Warning: Only found {len(test_data)} samples satisfying the constraints.")
    
    return test_data

def save_test_data(test_data: List[Dict], path: str):
    """
    Save sampled test data to a JSON file.
    Adds an ordinal 'idx' field to each sample for tracking.
    """
    # Add ordinal index to each sample
    for i, item in enumerate(test_data):
        item['idx'] = i

    if os.path.dirname(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(test_data, f)
    print(f"Test data saved to {path}")

def load_test_data(path: str) -> List[Dict]:
    """Load sampled test data from a JSON file."""
    with open(path, 'r') as f:
        return json.load(f)

def run_attribution_loop(
    llm_adapter: ModelAdapter,
    test_data: List[Dict],
    explainer_fn: Callable[[List[str], str, str], np.ndarray],
    output_path: str,
    save_interval: int = 5,
    llm_instrumented: Optional[Any] = None,
    max_workers: int = 1,
):
    """
    Generates attributions and saves them along with original data and model responses.
    Handles resuming and filling missing samples based on 'idx'.

    When `max_workers > 1`, samples are dispatched through a ThreadPoolExecutor.
    In that case `llm_instrumented` is ignored because InstrumentedModel shares a
    list across threads and cannot disambiguate per-sample stats; downstream
    consumers that need `context_length_stats` should use `max_workers=1`.
    """
    if os.path.dirname(output_path):
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Load existing results to identify completed indices
    existing_indices = set()
    if os.path.exists(output_path):
        with open(output_path, 'r') as f:
            for line in f:
                if line.strip():
                    try:
                        item = json.loads(line)
                        if 'data' in item and 'idx' in item['data']:
                            existing_indices.add(item['data']['idx'])
                    except json.JSONDecodeError:
                        continue
        print(f"Found {len(existing_indices)} cached results.")

    K = len(test_data)
    print(f"Starting attribution generation for {K} samples...")

    # Identify missing samples
    missing_samples = [s for s in test_data if s.get('idx') not in existing_indices]

    if not missing_samples:
        print("All samples already processed.")
        return []  # Return empty list, caller will reload full cache

    print(f"Processing {len(missing_samples)} missing samples with max_workers={max_workers}...")

    write_lock = threading.Lock()
    track_ctx = max_workers == 1 and llm_instrumented is not None and hasattr(
        llm_instrumented, 'get_context_stats_and_reset'
    )
    if max_workers > 1 and llm_instrumented is not None:
        print("  (context_length_stats skipped in parallel mode; InstrumentedModel is not thread-safe.)")

    def process_one(data: Dict) -> Optional[int]:
        original_idx = data.get('idx', 'unknown')
        segments, question = data['segment'], data['question']
        try:
            response = llm_adapter.get_response(segments, question)
            start_time = time.time()
            explainer_output = explainer_fn(segments, question, response)
            elapsed = time.time() - start_time

            if isinstance(explainer_output, tuple) and len(explainer_output) == 2:
                theta, new_segments = explainer_output
                if new_segments is not None:
                    data['segment'] = new_segments
            else:
                theta = explainer_output

            result = {
                'data': data,
                'response': response,
                'theta': theta.tolist() if isinstance(theta, np.ndarray) else theta,
                'time': elapsed,
            }
            if track_ctx:
                ctx_stats = llm_instrumented.get_context_stats_and_reset()
                if ctx_stats is not None:
                    result['context_length_stats'] = ctx_stats

            line = json.dumps(result) + '\n'
            with write_lock:
                with open(output_path, 'a') as f:
                    f.write(line)
            return original_idx if isinstance(original_idx, int) else None
        except Exception as e:
            import traceback
            print(f"Error processing sample idx={original_idx}: {e}")
            traceback.print_exc()
            return None

    if max_workers <= 1:
        for i, data in enumerate(missing_samples):
            original_idx = data.get('idx', 'unknown')
            print(f"Processing sample idx={original_idx} ({i+1}/{len(missing_samples)})...")
            done_idx = process_one(data)
            if done_idx is not None:
                existing_indices.add(done_idx)
    else:
        completed = 0
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {pool.submit(process_one, data): data.get('idx', 'unknown')
                       for data in missing_samples}
            for fut in as_completed(futures):
                completed += 1
                done_idx = fut.result()
                if done_idx is not None:
                    existing_indices.add(done_idx)
                print(f"  [{completed}/{len(missing_samples)}] sample idx={futures[fut]} done.")

    print(f"Attributions saved to {output_path}")
    return None

def infer_cache_path(output_path: str) -> str:
    """Infer the attribution cache path from the evaluation output path."""
    dirname = os.path.dirname(output_path)
    filename = os.path.basename(output_path)
    
    filename = filename.replace('.csv', '.jsonl')
    
    # Convention: output/results/ -> output/attr_cache/
    if 'results' in dirname:
        dirname = dirname.replace('results', 'attr_cache')
    
    return os.path.join(dirname, filename)

def run_evaluation_loop(
    llm_adapter: ModelAdapter,
    output_path: str,
    test_data: List[Dict] = None,
    explainer_fn: Callable[[List[str], str, str], np.ndarray] = None,
    attribution_cache_path: str = None,
    k_values: List[int] = [1, 3, 5],
    save_interval: int = 5,
    llm_instrumented: Optional[Any] = None,
    max_workers: int = 1,
):
    """
    Evaluation loop that can either run from scratch or use cached attributions.

    When `max_workers > 1`, per-sample evaluation is dispatched through a
    ThreadPoolExecutor. BERTScore calls are serialized behind a lock
    (BERTScorer is not documented thread-safe), and the periodic temp-CSV
    save is disabled under parallel mode (final write is authoritative).
    """
    # If no cache path is provided, infer it from output_path
    if attribution_cache_path is None:
        attribution_cache_path = infer_cache_path(output_path)

    # Ensure output directory exists before starting the loop
    if os.path.dirname(output_path):
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Initialize evaluation metrics once
    eval_metric = EvalMetric()
    
    metrics = ['log_prob_drop', 'bertscore']
    results_data = {f'{m}_k{k}': [] for m in metrics for k in k_values}
    results_data['idx'] = []
    results_data['time'] = []
    results_data['n_calls'] = []
    results_data['mean_segments_per_call'] = []
    results_data['mean_chars_per_call'] = []
    
    cached_results = []
    # Load data from cache if it exists
    if os.path.exists(attribution_cache_path):
        print(f"Loading attributions from cache: {attribution_cache_path}")
        with open(attribution_cache_path, 'r') as f:
            for line in f:
                if line.strip():
                    cached_results.append(json.loads(line))
        
        # Check if we have all required samples
        if test_data is not None:
            # Create set of indices present in cache
            cached_indices = set()
            for item in cached_results:
                if 'data' in item and 'idx' in item['data']:
                    cached_indices.add(item['data']['idx'])
            
            # Check if any requested samples are missing
            missing_indices = [s['idx'] for s in test_data if s.get('idx') not in cached_indices]
            
            if missing_indices:
                print(f"Cache is missing {len(missing_indices)} samples. Generating them now...")
                run_attribution_loop(llm_adapter, test_data, explainer_fn, attribution_cache_path, save_interval, llm_instrumented, max_workers=max_workers)

                # Reload cache after generation to get everything in order
                cached_results = []
                with open(attribution_cache_path, 'r') as f:
                    for line in f:
                        if line.strip():
                            cached_results.append(json.loads(line))
    else:
        # Run attribution loop from scratch
        if test_data is None or explainer_fn is None:
            raise ValueError(f"Must provide test_data and explainer_fn if no attribution_cache_path is provided or found at {attribution_cache_path}.")

        run_attribution_loop(llm_adapter, test_data, explainer_fn, attribution_cache_path, save_interval, llm_instrumented, max_workers=max_workers)
        
        # Load the newly generated cache
        cached_results = []
        with open(attribution_cache_path, 'r') as f:
            for line in f:
                if line.strip():
                    cached_results.append(json.loads(line))

    # Reorder cached results to match test_data order
    if test_data is not None:
        # Create a mapping from idx to result item
        idx_to_result = {}
        for item in cached_results:
            if 'data' in item and 'idx' in item['data']:
                idx_to_result[item['data']['idx']] = item
        
        # Reconstruct list in the order of test_data
        ordered_results = []
        for sample in test_data:
            idx = sample.get('idx')
            if idx in idx_to_result:
                ordered_results.append(idx_to_result[idx])
            else:
                print(f"Warning: Sample idx={idx} still missing after processing.")
        
        cached_results = ordered_results

    K = len(cached_results)
    print(f"Starting evaluation on {K} samples...")
    
    temp_path = output_path.replace('.csv', '_temp.csv')
    
    # Resumption Logic: Load existing temp results if available
    processed_indices = set()
    if os.path.exists(temp_path):
        try:
            print(f"Checking for partial results in {temp_path}...")
            df_existing = pd.read_csv(temp_path)
            if 'idx' in df_existing.columns:
                processed_indices = set(df_existing['idx'].unique())
                print(f"Found {len(processed_indices)} already processed samples.")
                
                # Reload existing data into results_data to preserve it
                for key in results_data.keys():
                    if key in df_existing.columns:
                        results_data[key] = df_existing[key].tolist()
            else:
                print("Warning: Existing temp file missing 'idx' column. Starting from scratch.")
        except Exception as e:
            print(f"Error reading temp file: {e}. Starting from scratch.")

    bert_lock = threading.Lock()
    results_lock = threading.Lock()

    # BERTScorer is not documented thread-safe; serialize it.
    _original_bertscore = eval_metric.calculate_bertscore

    def _threadsafe_bertscore(pred, ref):
        with bert_lock:
            return _original_bertscore(pred, ref)

    def evaluate_one(item):
        data = item['data']
        data_idx = data.get('idx')
        if data_idx in processed_indices:
            return None
        segments, question = data['segment'], data['question']
        response = item['response']
        theta = np.array(item['theta'])
        try:
            log_likelihood, response_tokens = llm_adapter.get_log_likelihood_with_tokens(segments, question, response)
            current = {}
            for k in k_values:
                k_eff = min(k, len(segments))
                if k_eff == 0:
                    lp_drop, bert = 0.0, 1.0
                else:
                    perturbed_segments = get_perturbed_segments(segments, theta, k=k_eff)
                    perturbed_response = llm_adapter.get_response(perturbed_segments, question)
                    perturbed_log_likelihood = llm_adapter.get_log_likelihood(perturbed_segments, question, response, response_tokens=response_tokens)
                    lp_drop = eval_metric.calculate_avg_log_prob_diff(perturbed_log_likelihood, log_likelihood)
                    bert = _threadsafe_bertscore(perturbed_response, response)
                current[f'log_prob_drop_k{k}'] = lp_drop
                current[f'bertscore_k{k}'] = bert
            current['idx'] = data_idx
            current['time'] = item.get('time', None)
            ctx = item.get('context_length_stats') or {}
            current['n_calls'] = ctx.get('n_calls')
            current['mean_segments_per_call'] = ctx.get('mean_segments')
            current['mean_chars_per_call'] = ctx.get('mean_chars')
            return current
        except Exception as e:
            import traceback
            print(f"Error evaluating sample idx={data_idx}: {e}")
            traceback.print_exc()
            return None

    def _commit(current):
        if current is None:
            return
        for key in results_data.keys():
            if key in current:
                results_data[key].append(current[key])

    if max_workers <= 1:
        for idx, item in enumerate(cached_results):
            data_idx = item['data'].get('idx')
            if data_idx in processed_indices:
                continue
            print(f"Evaluating sample {idx+1}/{K} (idx={data_idx})...")
            _commit(evaluate_one(item))
            if (idx + 1) % save_interval == 0:
                pd.DataFrame(results_data).to_csv(temp_path, index=False)
    else:
        todo = [item for item in cached_results if item['data'].get('idx') not in processed_indices]
        print(f"Evaluating {len(todo)} samples with max_workers={max_workers}...")
        completed = 0
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {pool.submit(evaluate_one, item): item['data'].get('idx') for item in todo}
            for fut in as_completed(futures):
                completed += 1
                result = fut.result()
                with results_lock:
                    _commit(result)
                if completed % 20 == 0 or completed == len(todo):
                    print(f"  [{completed}/{len(todo)}] sample idx={futures[fut]} done.")

    # Save final results
    pd.DataFrame(results_data).to_csv(output_path, index=False)
    print(f"Results saved to {output_path}")

    # Remove temp file if it exists
    if os.path.exists(temp_path):
        os.remove(temp_path)
