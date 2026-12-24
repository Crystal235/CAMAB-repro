from typing import List, Optional
import numpy as np
from tqdm import tqdm
from llmexp.llm.llm_base import LLMModel   

class MABExplainer:
    def __init__(self, model: LLMModel):
        self.model = model
    
    def attribute(self, segments: List[str], segment_mask: np.ndarray):
        pass
    
    def sample_segments(self, segments: List[str], super_arm: np.ndarray):
        """
        Sample segments given super arm (binary mask).
        """
        sampled_indices = np.where(super_arm == 1)[0]
        # get the segments
        sampled_segments = [segments[i] for i in sampled_indices]
        return sampled_segments
    
    def oracle(self, theta: np.ndarray, top_p=0.2, top_k=None):
        """
        Oracle that returns a binary mask for segment selection.
        Args:
            theta: probability distribution array
            top_p: proportion of segments to select (used if top_k is None)
            top_k: exact number of top segments to select
        Returns:
            Binary mask array where 1 indicates selected segments
        """
        # Get indices of top segments
        num_to_select = top_k if top_k is not None else int(len(theta) * top_p)
        top_indices = np.argsort(theta)[::-1][:num_to_select]
        
        # Create and return binary mask
        mask = np.zeros(len(theta))
        mask[top_indices] = 1
        return mask.astype(int)
    
    def calculate_loo_priors(self, segments: List[str], question: str, response: str, 
                             full_ll: float, response_tokens: Optional[List[str]] = None) -> np.ndarray:
        """
        Calculate Leave-One-Out scores to use as prior means.
        """
        n_arms = len(segments)
        loo_scores = np.zeros(n_arms)
        
        for i in range(n_arms):
            # Create context without the current segment
            remaining_segments = [segments[j] for j in range(n_arms) if j != i]
            
            # Get output with ablated context
            ablated_ll = self.get_log_likelihood(remaining_segments, question, response, response_tokens)
            
            # Importance = Drop in Likelihood (Full - Ablated)
            # If Full > Ablated, importance is positive (segment was helpful)
            importance = full_ll - ablated_ll
            loo_scores[i] = importance
            
        return loo_scores

    def thompson_sampling(self, segments: List[str], question: str, response: str, response_tokens: Optional[List[str]] = None, n_iter=100,
                        prior_mean=0.0, prior_variance=1.0, noise_variance=0.01,
                        init_strategy: str = "random", return_diagnostics: bool = False):
        """
        Uses Linear Thompson Sampling with a bias (intercept) term.
        Model: Reward ~ N(w^T x, noise_variance)
        where x = [1, segment_mask...] and w = [bias, segment_weights...]
        """
        n_arms = len(segments)
        d = n_arms + 1  # +1 for bias term
        
        # Precision matrix B (inverse of covariance) and weighted sum f
        # Prior: w ~ N(mu_0, B_0^-1)
        # B_0 = (1/prior_variance) * I
        B = np.eye(d) * (1.0 / prior_variance)
        f = np.zeros(d)
        mu_hat = np.zeros(d)

        # Initialize Priors
        if init_strategy == "loo":
            # Get baseline rewards
            full_segment_rewards, empty_segment_rewards = self.get_baseline_rewards(segments, question, response, response_tokens)
            
            # Calculate LOO scores (estimates for segment weights)
            print("Initializing with Leave-One-Out...")
            loo_scores = self.calculate_loo_priors(segments, question, response, full_segment_rewards, response_tokens)
            
            # Initialize mean estimates
            mu_hat[0] = empty_segment_rewards  # Bias term
            mu_hat[1:] = loo_scores            # Segment weights
            
            # Update f to reflect this initialization (since mu = B^-1 f => f = B mu)
            # We assume stronger confidence (higher precision) for the initialization?
            # Or just start with these means and standard prior precision.
            f = B @ mu_hat
        else:
            # Default initialization
            mu_hat[0] = prior_mean  # Bias
            mu_hat[1:] = prior_mean # Weights
            f = B @ mu_hat
        
        for t in tqdm(range(1, n_iter + 1), desc="LinTS Sampling"):
            # Step 1: Sample w_tilde ~ N(mu_hat, B^-1)
            # Use Cholesky decomposition for stability
            try:
                L = np.linalg.cholesky(B)
                # Sample: mu_hat + L^-T * z, where z ~ N(0, I)
                z = np.random.standard_normal(d)
                w_tilde = mu_hat + np.linalg.solve(L.T, z)
            except np.linalg.LinAlgError:
                # Fallback to perturbed simple sampling if Cholesky fails
                w_tilde = np.random.multivariate_normal(mu_hat, np.linalg.pinv(B))
            
            # Extract segment weights for selection (ignore bias for ranking)
            theta_segments = w_tilde[1:]

            # Step 2: Select super-arm
            # Improved Oracle: Select all segments with positive contribution > 0
            if np.any(theta_segments > 0):
                super_arm = (theta_segments > 0).astype(int)
            else:
                # Fallback: if all negative, pick the least negative one (top-1) to maintain exploration
                super_arm = np.zeros(n_arms)
                super_arm[np.argmax(theta_segments)] = 1
            
            # Construct feature vector x: [1, mask...]
            x = np.concatenate(([1], super_arm))

            # Step 3: Query and observe reward
            # Pass super_arm mask to pull
            reward = self.pull(segments, super_arm, question, response, response_tokens=response_tokens)

            # Step 4: Update Linear Gaussian Posterior
            # B_new = B_old + (x x^T) / noise_variance
            # f_new = f_old + (x * reward) / noise_variance
            outer_x = np.outer(x, x)
            B += outer_x / noise_variance
            f += x * reward / noise_variance
            
            # Update mean estimate
            # mu_hat = B^-1 f
            mu_hat = np.linalg.solve(B, f)

        # The attribution scores are the learned weights for the segments (excluding bias)
        attribution_scores = mu_hat[1:]
        bias_term = mu_hat[0]

        if return_diagnostics:
            diagnostics = {
                "mu_hat": mu_hat,
                "B": B,
                "f": f,
                "bias": bias_term,
                "attribution_scores": attribution_scores,
            }
            return segments, attribution_scores, diagnostics

        return segments, attribution_scores
    
    def get_baseline_rewards(self, segments: List[str], question: str, response: str, response_tokens: Optional[List[str]] = None):
        full_segment_rewards = self.get_log_likelihood(segments, question, response, response_tokens)
        empty_segment_rewards = self.get_log_likelihood([""], question, response, response_tokens)
        return full_segment_rewards, empty_segment_rewards

    def pull(self, segments: List[str], super_arm: np.ndarray, question: str, response: str, response_tokens: Optional[List[str]] = None):
        """
        Pull the super arm and observe the reward.
        """
        # get the segments
        sampled_segments = self.sample_segments(segments, super_arm)
        rewards = self.get_log_likelihood(sampled_segments, question, response, response_tokens)
        
        # Use raw log probability as reward
        # This means the MAB learns the expected log-likelihood of subsets containing the segment.
        return rewards
        
    
    def get_response(self, segments: List[str], question: str):
        # Using LLMModel's generate_from_segments
        choice = self.model.generate_from_segments(segments, question)
        return choice.text

    def get_log_likelihood(self, segments: List[str], question: str, response: str, response_tokens: Optional[List[str]] = None):
        # Using LLMModel's get_logprobs_from_segments
        # Returns a dict with token_logprobs
        result = self.model.get_logprobs_from_segments(segments, question, response, response_tokens=response_tokens)
        
        if result and 'token_logprobs' in result:
            token_logprobs = result['token_logprobs']
            if not token_logprobs:
                return -1e9 # Return a very low log prob if list is empty
            return np.mean(token_logprobs)
        else:
            return -1e9 # Error case
