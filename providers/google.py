"""providers/google.py — Google Gemini provider (models/ prefix required)."""

import os, time
from providers.base import BaseProvider, Message, ModelResponse


class GoogleProvider(BaseProvider):
    name = "google"

    def __init__(self):
        from google import genai
        self.client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))

    def is_available(self) -> bool:
        try:
            list(self.client.models.list())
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
            from google.genai import types

            # Build conversation — Gemini uses "user"/"model" roles
            history = []
            system_prompt = None
            for m in messages:
                if m.role == "system":
                    system_prompt = m.content
                elif m.role == "user":
                    history.append({"role": "user", "parts": [{"text": m.content}]})
                elif m.role == "assistant":
                    history.append({"role": "model", "parts": [{"text": m.content}]})

            config = types.GenerateContentConfig(
                max_output_tokens=max_tokens,
                temperature=temperature,
                system_instruction=system_prompt,
            )

            # Last user message is the prompt
            prompt = history[-1]["parts"][0]["text"] if history else ""
            conv_history = history[:-1] if len(history) > 1 else []

            if conv_history:
                chat = self.client.chats.create(model=model, history=conv_history, config=config)
                resp = chat.send_message(prompt)
            else:
                resp = self.client.models.generate_content(
                    model=model, contents=prompt, config=config
                )

            latency = (time.perf_counter() - t0) * 1000
            text = resp.text or ""
            usage = resp.usage_metadata
            pt = getattr(usage, "prompt_token_count", len(prompt.split()) * 4 // 3)
            ct = getattr(usage, "candidates_token_count", len(text.split()) * 4 // 3)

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
