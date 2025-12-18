import threading

from gpt4all import GPT4All


class LocalLLM:
    """
    Lazy-load GPT4All model, thread-safe.
    """
    def __init__(self, model_path: str):
        self.model_path = model_path
        self.model = None
        self.lock = threading.Lock()

    def _load_model(self):
        if self.model is None:
            print("[INFO] Loading GPT4All model...")
            self.model = GPT4All(
                model_name=self.model_path,
                model_path=self.model_path,
                allow_download=False,
                verbose=False
            )
            print("[INFO] Model loaded.")

    def generate(self, prompt: str, max_tokens=256, temp=0.2, repeat_penalty=1.1) -> str:
        """
        Generate response with GPT4All safely.
        """
        with self.lock:
            self._load_model()
            try:
                return self.model.generate(
                    prompt,
                    max_tokens=max_tokens,
                    temp=temp,
                    repeat_penalty=repeat_penalty
                )
            except Exception as e:
                return f"[LLM FAILURE] {type(e).__name__}: {e}"

