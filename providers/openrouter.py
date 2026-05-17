"""providers/openrouter.py — OpenRouter provider (free models)."""

import os, time
from providers.base import BaseProvider, Message, ModelResponse


OR_HEADERS = {
    "HTTP-Referer": "https://github.com/ai-orchestrator",
    "X-Title": "AI Orchestrator",
}


class OpenRouterProvider(BaseProvider):
    name = "openrouter"

    def __init__(self):
        from openai import OpenAI
        self.client = OpenAI(
            api_key=os.getenv("OPENROUTER_API_KEY"),
            base_url="https://openrouter.ai/api/v1",
        )

    def is_available(self) -> bool:
        try:
            import requests
            r = requests.get(
                "https://openrouter.ai/api/v1/models",
                headers={"Authorization": f"Bearer {os.getenv('OPENROUTER_API_KEY', '')}"},
                timeout=5,
            )
            return r.status_code == 200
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
                extra_headers=OR_HEADERS,
            )
            latency = (time.perf_counter() - t0) * 1000
            text = resp.choices[0].message.content or ""
            pt = resp.usage.prompt_tokens if resp.usage else len(str(messages)) // 4
            ct = resp.usage.completion_tokens if resp.usage else len(text) // 4

            return ModelResponse(
                text=text.strip(),
                model=model,
                provider=self.name,
                latency_ms=round(latency, 1),
                prompt_tokens=pt,
                completion_tokens=ct,
                cost_usd=0.0,  # free tier
            )
        except Exception as e:
            latency = (time.perf_counter() - t0) * 1000
            return ModelResponse(
                text="", model=model, provider=self.name,
                latency_ms=round(latency, 1),
                prompt_tokens=0, completion_tokens=0, cost_usd=0.0,
                error=str(e),
            )
