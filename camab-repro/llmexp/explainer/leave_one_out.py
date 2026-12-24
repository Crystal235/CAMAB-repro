import torch
import os
import json
import numpy as np
from typing import List, Tuple, Optional
from tqdm import tqdm
from llmexp.llm.llm_base import LLMModel

class LeaveOneOutWrapper:
    def __init__(self, model: LLMModel):
        """
        Initialize the Leave-One-Out attribution wrapper.
        
        Args:
            model: The LLM model (LLMModel instance)
        """
        self.model = model


    def attribute(self, segments: List[str], query: str, response: str, response_tokens: Optional[List[str]] = None) -> Tuple[List[str], List[List[float]]]:
        """
        Perform leave-one-out attribution on the segments with respect to the query.
        
        Args:
            segments: List of input segments
            query: The query text
            response: The model's response text
            response_tokens: Optional list of response tokens to ensure consistent tokenization
            
        Returns:
            Tuple of (sources, attributions) where:
            - sources are the segments
            - attributions is a list of K lists (where K is number of response tokens).
              Each inner list has N elements (where N is number of segments).
        """
        # Get baseline output with full context
        # We MUST capture the tokens here to enforce consistency during ablation
        result = self.model.get_logprobs_from_segments(segments, query, response, response_tokens=response_tokens)
        baseline_logprobs = np.array(result['token_logprobs'])
        target_tokens = result.get('tokens', None)
        
        # Calculate importance scores for each segment
        importance_scores = []
        
        for i, segment in enumerate(tqdm(segments, desc="LOO Attribution", leave=False)):
            # Create context without the current segment
            remaining_segments = [s for j, s in enumerate(segments) if j != i]

            # Get output with ablated context, enforcing the SAME target tokens
            ablated_logprobs = self._get_logprobs(remaining_segments, query, response, response_tokens=target_tokens)
            
            # Calculate importance as the difference in log probability
            # Shapes are now guaranteed to match
            diff = baseline_logprobs - ablated_logprobs
            importance_scores.append(diff)
        
        # importance_scores is currently (N_segments, K_tokens)
        # Transpose to get (K_tokens, N_segments)
        importance_scores = np.array(importance_scores).T
        
        return segments, importance_scores.tolist()

    def _get_logprobs(self, segments: List[str], question: str, response: str, response_tokens: Optional[List[str]] = None) -> np.ndarray:
        """
        Helper to get the token log probabilities as a numpy array.
        """
        result = self.model.get_logprobs_from_segments(segments, question, response, response_tokens=response_tokens)
        return np.array(result['token_logprobs'])
