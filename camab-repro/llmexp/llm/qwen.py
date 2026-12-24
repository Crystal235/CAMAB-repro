from llmexp.llm.llm_base import LLMModel
from llmexp.llm.smollm import LLMWrapper

class QwenModel(LLMModel):
    def __init__(self, model: str = "Qwen/Qwen2.5-7B-Instruct-Turbo", api_key: str = None, system_message: str = "You are a helpful assistant.",
                 min_interval: float = 0.1, max_workers: int = 1):
        self.system_message = system_message
        super().__init__(model=model, api_key=api_key, template=self._template_fn,
                         min_interval=min_interval, max_workers=max_workers)

    def _template_fn(self, prompt: str) -> str:
        return f"""<|im_start|>system
{self.system_message}<|im_end|>
<|im_start|>user
{prompt}<|im_end|>
<|im_start|>assistant
"""

class QwenWrapper(LLMWrapper):
    def __init__(
        self,
        checkpoint="Qwen/Qwen2.5-7B-Instruct",
        device="cuda",
        access_token=None,
        task='qa'
    ):
        super().__init__(
            checkpoint=checkpoint,
            device=device,
            access_token=access_token,
            task=task
        )

    def generate_from_segments(self, segments, question):
        """
        CAMAB-compatible generation interface.

        Returns an object with a `.text` attribute, matching
        the interface expected by ModelAdapter.
        """
        response = self.get_response(segments, question)

        class Response:
            def __init__(self, text):
                self.text = text

        return Response(response)
