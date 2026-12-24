from llmexp.llm.llm_base import LLMModel
from llmexp.llm.smollm import LLMWrapper

class LlamaModel(LLMModel):
    def __init__(self, model: str = "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo", api_key: str = None, system_message: str = "You are a helpful assistant.",
                 min_interval: float = 0.1, max_workers: int = 1):
        self.system_message = system_message
        super().__init__(model=model, api_key=api_key, template=self._template_fn,
                         min_interval=min_interval, max_workers=max_workers)

    def _template_fn(self, prompt: str) -> str:
        return f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>

{self.system_message}<|eot_id|><|start_header_id|>user<|end_header_id|>

{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>

"""

class LlamaWrapper(LLMWrapper):
    def __init__(self, checkpoint="meta-llama/Meta-Llama-3.1-8B-Instruct", device="cuda", access_token=None, task='qa'):
        super().__init__(checkpoint=checkpoint, device=device, access_token=access_token, task=task)

if __name__ == "__main__":
    # Example usage
    # llm = LLMModel() # Base model without template
    print("Testing LlamaModel with default system message...")
    llm = LlamaModel()
    
    # ... usage ...
    
    print("\nTesting LlamaModel with CUSTOM system message...")
    custom_llm = LlamaModel(system_message="You are a pirate.")
    print(f"System message: {custom_llm.system_message}")
    
    # Check if template uses it
    print(f"Template preview: {custom_llm.template('Hello')[0:100]}...")
    
    print("Testing generate...")
    # Note: Ensure TOGETHER_API_KEY is set in environment variables
    try:
        gen_logprobs = llm.generate("What is the capital of France?", max_tokens=10)
        # Handle accessing attributes from the API response object
        if hasattr(gen_logprobs, 'tokens'):
            print(f"Generated tokens: {gen_logprobs.tokens}")
        else:
            print(f"Generated tokens: {gen_logprobs.get('tokens')}")
    except Exception as e:
        print(f"Generate failed: {e}")
    
    print("\nTesting get_logprobs...")
    try:
        prompt_text = "What is the capital of France?"
        # Note: Response usually should start with a space or appropriate token if not handled by template's end
        # The template ends with newlines, so the response starts immediately.
        response_text = "The capital of France is Paris." 
        logprobs_data = llm.get_logprobs(prompt_text, response_text)
        if logprobs_data:
            print(f"Response tokens: {logprobs_data['tokens']}")
            print(f"Response logprobs: {logprobs_data['token_logprobs']}")
    except Exception as e:
        print(f"get_logprobs failed: {e}")
