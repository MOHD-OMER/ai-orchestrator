"""providers/groq.py — Groq provider (9 confirmed working models)."""

import os, re, time
from providers.base import BaseProvider, Message, ModelResponse


class GroqProvider(BaseProvider):
    name = "groq"

    def __init__(self):
        from groq import Groq
        self.client = Groq(api_key=os.getenv("GROQ_API_KEY"))

    def is_available(self) -> bool:
        try:
            self.client.models.list()
            return True
        except Exception:
            return False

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
        t0 = time.perf_counter()
        try:
            resp = self.client.chat.completions.create(
                model=model,
                messages=[{"role": m.role, "content": m.content} for m in messages],
                max_tokens=max_tokens,
                temperature=temperature,
            )
            latency = (time.perf_counter() - t0) * 1000
            text = resp.choices[0].message.content or ""

            # Strip <think> tags from Qwen models
            if model_config.get("strip_think_tags"):
                text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

            pt = resp.usage.prompt_tokens
            ct = resp.usage.completion_tokens
            return ModelResponse(
                text=text.strip(),
                model=model,
                provider=self.name,
                latency_ms=round(latency, 1),
                prompt_tokens=pt,
                completion_tokens=ct,
                cost_usd=self._calc_cost(model_config, pt, ct),
            )
        except Exception as e:
            latency = (time.perf_counter() - t0) * 1000
            return ModelResponse(
                text="", model=model, provider=self.name,
                latency_ms=round(latency, 1),
                prompt_tokens=0, completion_tokens=0, cost_usd=0.0,
                error=str(e),
            )
