from together import Together
import os
import threading
import time
from typing import List, Union, Optional

class LLMModel:
    def __init__(self, model: str = "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo", api_key: str = None, template=None,
                 min_interval: float = 0.1, max_workers: int = 1):
        self.client = Together(
            api_key=api_key,
            timeout=30.0,
            max_retries=5,
        )
        self.model = model
        self.template = template
        self._last_call_time = 0.0
        self._min_interval = min_interval
        self._rate_lock = threading.Lock() if max_workers > 1 else None

    def _wait_for_rate_limit(self):
        """Ensures at least self._min_interval seconds between API calls."""
        if self._min_interval <= 0:
            return
        if self._rate_lock is not None:
            with self._rate_lock:
                now = time.time()
                elapsed = now - self._last_call_time
                if elapsed < self._min_interval:
                    time.sleep(self._min_interval - elapsed)
                self._last_call_time = time.time()
        else:
            now = time.time()
            elapsed = now - self._last_call_time
            if elapsed < self._min_interval:
                time.sleep(self._min_interval - elapsed)
            self._last_call_time = time.time()

    def generate(self, prompt: str, max_tokens: int = 2048, logprobs: int = 1, temperature: float = 0.0, **kwargs):
        """
        Generates a response for the given prompt and returns the completion choice object.
        Uses Together SDK's built-in timeout and retry logic with rate limiting.
        Defaults to greedy decoding (temperature=0.0).
        """
        if self.template:
            final_prompt = self.template(prompt)
        else:
            final_prompt = prompt

        params = {
            "model": self.model,
            "prompt": final_prompt,
            "logprobs": logprobs,
            "max_tokens": max_tokens,
            "temperature": temperature
        }
        params.update(kwargs)
        
        self._wait_for_rate_limit()
        completion = self.client.completions.create(**params)
        
        if not completion.choices:
            raise ValueError(f"Together API returned no choices. Response: {completion}")
            
        return completion.choices[0]

    def get_logprobs(self, prompt: str, response_text: str, response_tokens: Optional[List[str]] = None, logprobs: int = 1, **kwargs) -> dict:
        """
        Calculates the logprobs for the response part when concatenated with the prompt.
        Uses Together SDK's built-in timeout and retry logic with rate limiting.
        """
        if self.template:
            formatted_prompt = self.template(prompt)
        else:
            formatted_prompt = prompt

        full_text = formatted_prompt + response_text
        
        params = {
            "model": self.model,
            "prompt": full_text,
            "logprobs": logprobs,
            "echo": True,
            "max_tokens": 1
        }
        params.update(kwargs)
        
        self._wait_for_rate_limit()
        completion = self.client.completions.create(**params)
        return self._process_logprobs_response(completion, formatted_prompt, response_tokens)

    def _process_logprobs_response(self, completion, formatted_prompt: str, response_tokens: Optional[List[str]]) -> Optional[dict]:
        """Helper to extract and filter logprobs from API response."""
        logprobs_data = None
        if hasattr(completion, 'prompt') and completion.prompt:
            logprobs_data = completion.prompt[0].logprobs
        elif hasattr(completion, 'choices') and completion.choices:
            logprobs_data = completion.choices[0].logprobs
            
        if not logprobs_data:
            return None

        def get_val(obj, key, default=[]):
            if isinstance(obj, dict):
                return obj.get(key, default)
            return getattr(obj, key, default)

        token_logprobs = get_val(logprobs_data, 'token_logprobs')
        tokens = get_val(logprobs_data, 'tokens')
        
        if response_tokens is not None:
            num_response_tokens = len(response_tokens)
            filtered_tokens = tokens[-num_response_tokens:]
            filtered_logprobs = token_logprobs[-num_response_tokens:]
            return {
                "tokens": filtered_tokens,
                "token_logprobs": filtered_logprobs,
            }
        
        start_char_idx = len(formatted_prompt)
        current_offset = 0
        filtered_tokens = []
        filtered_logprobs = []
        filtered_offsets = []
        
        for i, token in enumerate(tokens):
            if current_offset >= start_char_idx:
                filtered_tokens.append(token)
                filtered_logprobs.append(token_logprobs[i])
                filtered_offsets.append(current_offset)
            current_offset += len(token)
        
        return {
            "tokens": filtered_tokens,
            "token_logprobs": filtered_logprobs,
            "text_offset": filtered_offsets
        }

    def format_prompt(self, segments: List[str], question: str) -> str:
        context = " ".join(segments)
        return f"Context: {context}\n\n Question: {question} \n"

    def generate_from_segments(self, segments: List[str], question: str, **kwargs):
        prompt = self.format_prompt(segments, question)
        return self.generate(prompt, **kwargs)

    def get_logprobs_from_segments(self, segments: List[str], question: str, response_text: str, response_tokens: Optional[List[str]] = None, **kwargs) -> dict:
        prompt = self.format_prompt(segments, question)
        if response_tokens:
            eos_tokens = ["<|eot_id|>", "</s>", "<|endoftext|>", "<|im_end|>"]
            last_token = response_tokens[-1]
            if last_token in eos_tokens and not response_text.endswith(last_token):
                response_text += last_token
        return self.get_logprobs(prompt, response_text, response_tokens, **kwargs)
