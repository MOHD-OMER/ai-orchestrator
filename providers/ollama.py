"""providers/ollama.py — Ollama local provider with RAM safety check."""

import time, requests
from providers.base import BaseProvider, Message, ModelResponse

OLLAMA_BASE = "http://localhost:11434"


class OllamaProvider(BaseProvider):
    name = "ollama"

    def is_available(self) -> bool:
        try:
            r = requests.get(f"{OLLAMA_BASE}/api/tags", timeout=3)
            return r.status_code == 200
        except Exception:
            return False

    def list_models(self) -> list[str]:
        try:
            r = requests.get(f"{OLLAMA_BASE}/api/tags", timeout=3)
            return [m["name"] for m in r.json().get("models", [])]
        except Exception:
            return []

    def _check_memory(self, model: str) -> bool:
        """Skip models that need more RAM than available."""
        import psutil
        available_gb = psutil.virtual_memory().available / 1e9
        # qwen3.5 needs ~15GB, llama3.2:3b needs ~3GB
        needed = 15.0 if "qwen3.5" in model else 3.0
        if available_gb < needed:
            return False
        return True

    def generate(
        self,
        messages: list[Message],
        model: str,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        stream: bool = False,
        model_config: dict = None,
    ) -> ModelResponse:
        model_config = model_config or {}

        # Safety check — skip if not enough RAM
        if not self._check_memory(model):
            return ModelResponse(
                text="", model=model, provider=self.name,
                latency_ms=0, prompt_tokens=0, completion_tokens=0, cost_usd=0.0,
                error=f"Insufficient RAM for {model} — skipping to next provider",
            )

        t0 = time.perf_counter()
        try:
            payload = {
                "model": model,
                "messages": [{"role": m.role, "content": m.content} for m in messages],
                "stream": False,
                "options": {"temperature": temperature, "num_predict": max_tokens},
            }
            resp = requests.post(f"{OLLAMA_BASE}/api/chat", json=payload, timeout=120)
            resp.raise_for_status()
            data = resp.json()

            latency = (time.perf_counter() - t0) * 1000
            text = data.get("message", {}).get("content", "")
            pt = data.get("prompt_eval_count", 0)
            ct = data.get("eval_count", 0)

            return ModelResponse(
                text=text.strip(),
                model=model,
                provider=self.name,
                latency_ms=round(latency, 1),
                prompt_tokens=pt,
                completion_tokens=ct,
                cost_usd=0.0,
            )
        except Exception as e:
            latency = (time.perf_counter() - t0) * 1000
            return ModelResponse(
                text="", model=model, provider=self.name,
                latency_ms=round(latency, 1),
                prompt_tokens=0, completion_tokens=0, cost_usd=0.0,
                error=str(e),
            )
