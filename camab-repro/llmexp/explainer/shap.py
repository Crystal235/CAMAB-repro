import numpy as np
from typing import List, Optional
import shap
from tqdm import tqdm
from llmexp.llm.llm_base import LLMModel
from scipy.special import comb
from sklearn.linear_model import Ridge

class SHAPExplainer:
    def __init__(self, model: LLMModel):
        self.model = model
        
    def attribute(self, segments: List[str], query: str, response: str, response_tokens: Optional[List[str]] = None, num_ablations: int = 20):
        """
        Attribute importance to segments in the context using SHAP values.
        Calculates attribution for each response token individually and returns the average.
        
        Args:
            segments: List of segments to analyze
            query: The query/question
            response: The model's response to evaluate
            response_tokens: Optional list of response tokens to ensure consistent tokenization
            num_ablations: Number of background samples to use for SHAP
            
        Returns:
            Tuple of (sources, attributions) where:
            - sources are the segments
            - attributions is a list of K lists (where K is number of response tokens).
              Each inner list has N elements (where N is number of segments).
        """
        # 1. Get initial logprobs to fix the token sequence for consistency
        full_res = self.model.get_logprobs_from_segments(segments, query, response, response_tokens=response_tokens)
        if not full_res or "tokens" not in full_res:
            return segments, [], []
        
        target_tokens = full_res["tokens"]
        num_tokens = len(target_tokens)

        # 2. Define explainer function that returns per-token probabilities
        def model_fn(masks):
            # SHAP passing multiple masks in a batch
            all_probs = []
            for mask in tqdm(masks, desc="SHAP evaluations", leave=False):
                mask = mask.reshape(-1).tolist()
                segments_to_keep = [sent for sent, m in zip(segments, mask) if m]
                
                # Get logprobs for the fixed token sequence
                logprobs_res = self.model.get_logprobs_from_segments(
                    segments_to_keep, 
                    query, 
                    response, 
                    response_tokens=target_tokens
                )
                
                if logprobs_res and "token_logprobs" in logprobs_res:
                    token_logprobs = np.array(logprobs_res["token_logprobs"])
                    all_probs.append(token_logprobs)
                else:
                    # Fallback to very low log-probability
                    all_probs.append(np.full(num_tokens, -100.0))
                    
            return np.array(all_probs)
            
        # 3. Initialize KernelExplainer with a 2D baseline
        zero_mask = np.zeros((1, len(segments)))
        explainer = shap.KernelExplainer(model_fn, zero_mask)
        
        # 4. Create a 2D mask for the full input
        full_mask = np.ones((1, len(segments)))
        
        # 5. Get SHAP values for all tokens
        # Since we pass a single sample (full_mask), shap_values for multiple outputs (tokens)
        # returns a list of arrays, where each array is (1, N_segments).
        shap_results = explainer.shap_values(full_mask, nsamples=num_ablations)
        
        # 6. Process SHAP results into a (K_tokens, N_segments) matrix
        # shap_results is (1, N_segments, K_tokens) -> Need (K_tokens, N_segments)
        attributions = shap_results[0].T.tolist()

        return segments, attributions

