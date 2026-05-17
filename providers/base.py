"""providers/base.py — Abstract base class for all providers."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional
import time


@dataclass
class Message:
    role: str   # "user" | "assistant" | "system"
    content: str


@dataclass
class ModelResponse:
    text: str
    model: str
    provider: str
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    error: Optional[str] = None
    think_text: Optional[str] = None   # extracted <think>…</think> content

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def success(self) -> bool:
        return self.error is None and bool(self.text.strip())


class BaseProvider(ABC):
    name: str = "base"

    @abstractmethod
    def generate(
        self,
        messages: list[Message],
        model: str,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        stream: bool = False,
    ) -> ModelResponse:
        pass

    @abstractmethod
    def is_available(self) -> bool:
        """Check if provider is reachable."""
        pass

    def _calc_cost(
        self,
        model_config: dict,
        prompt_tokens: int,
        completion_tokens: int,
    ) -> float:
        inp = model_config.get("cost_per_1k_input", 0)
        out = model_config.get("cost_per_1k_output", 0)
        return (prompt_tokens / 1000) * inp + (completion_tokens / 1000) * out

    def _timed_call(self, fn) -> tuple[any, float]:
        t0 = time.perf_counter()
        result = fn()
        return result, (time.perf_counter() - t0) * 1000
