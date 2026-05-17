"""
core/orchestrator.py — The brain of the AI orchestration system.

Routes each request to the best available model based on:
  - Task type (auto-classified)
  - Provider availability
  - Latency requirements
  - Cost preference
  - Privacy requirements
  - Fallback chain on failure
"""

import os, yaml, logging, time
from concurrent.futures import ThreadPoolExecutor, as_completed, TimeoutError as FuturesTimeout
from pathlib import Path
from typing import Optional

from providers.base import Message, ModelResponse
from providers.groq import GroqProvider
from providers.google import GoogleProvider
from providers.openrouter import OpenRouterProvider
from providers.ollama import OllamaProvider
from core.task_classifier import classify_task, classify_with_confidence

logger = logging.getLogger(__name__)

CONFIG_PATH = Path(__file__).parent.parent / "config" / "models.yaml"


class Orchestrator:

    def __init__(self):
        self.config = self._load_config()
        self.providers = self._init_providers()
        self.stats = {
            "total_requests": 0,
            "total_cost_usd": 0.0,
            "provider_usage": {},
            "task_distribution": {},
            "errors": 0,
        }
        logger.info(f"Orchestrator ready — {len(self.providers)} providers loaded")

    def _load_config(self) -> dict:
        with open(CONFIG_PATH, encoding='utf-8') as f:
            return yaml.safe_load(f)

    def _init_providers(self) -> dict:
        providers = {}
        if os.getenv("GROQ_API_KEY"):
            try:
                providers["groq"] = GroqProvider()
                logger.info("✅ Groq provider loaded")
            except Exception as e:
                logger.warning(f"❌ Groq failed: {e}")

        if os.getenv("GOOGLE_API_KEY"):
            try:
                providers["google"] = GoogleProvider()
                logger.info("✅ Google provider loaded")
            except Exception as e:
                logger.warning(f"❌ Google failed: {e}")

        if os.getenv("OPENROUTER_API_KEY"):
            try:
                providers["openrouter"] = OpenRouterProvider()
                logger.info("✅ OpenRouter provider loaded")
            except Exception as e:
                logger.warning(f"❌ OpenRouter failed: {e}")

        try:
            ollama = OllamaProvider()
            if ollama.is_available():
                providers["ollama"] = ollama
                logger.info("✅ Ollama provider loaded")
            else:
                logger.warning("⚠ Ollama not running — skipping")
        except Exception as e:
            logger.warning(f"❌ Ollama failed: {e}")

        return providers

    def _parse_model_ref(self, ref: str) -> tuple[str, str]:
        """Parse 'groq/llama-3.1-8b-instant' → ('groq', 'llama-3.1-8b-instant')"""
        parts = ref.split("/", 1)
        return parts[0], parts[1] if len(parts) > 1 else parts[0]

    def _get_model_config(self, provider: str, model: str) -> dict:
        """Get model config from yaml."""
        return (
            self.config.get("providers", {})
            .get(provider, {})
            .get("models", {})
            .get(model, {})
        )

    def _get_fallback_chain(self, task: str) -> list[str]:
        """Get ordered fallback chain for a task type."""
        routing = self.config.get("routing", {})
        return routing.get(task, routing.get("simple_qa", []))

    def chat(
        self,
        message: str,
        history: list[dict] = None,
        task_override: str = None,
        provider_override: str = None,
        model_override: str = None,
        prefer_speed: bool = False,
        prefer_quality: bool = False,
        prefer_free: bool = False,
        prefer_private: bool = False,
        max_tokens: int = 4096,
        temperature: float = 0.7,
    ) -> ModelResponse:
        """
        Main entry point. Routes message to best model automatically.
        """
        self.stats["total_requests"] += 1
        t_start = time.perf_counter()

        # Build message history
        messages = []
        # System prompt: suppress runaway thinking on Qwen-family models
        messages.append(Message(
            role="system",
            content=(
                "You are a concise, expert assistant. "
                "Think briefly, then give a clear direct answer with working code when asked. "
                "Do not over-explain your reasoning process — keep thinking short and output focused."
            )
        ))
        for h in (history or []):
            messages.append(Message(role=h["role"], content=h["content"]))
        messages.append(Message(role="user", content=message))

        # Classify task
        if task_override:
            task = task_override
            classification = {"task": task, "confidence": "manual"}
        else:
            classification = classify_with_confidence(message)
            task = classification["task"]

        # Override: private always goes local
        if prefer_private:
            task = "private_sensitive"

        logger.info(f"Task: {task} | Confidence: {classification.get('confidence')} | Message: {message[:60]}...")
        self.stats["task_distribution"][task] = self.stats["task_distribution"].get(task, 0) + 1

        # Direct override
        if provider_override and model_override:
            return self._call_provider(
                provider_override, model_override, messages, max_tokens, temperature
            )

        # Get fallback chain
        chain = self._get_fallback_chain(task)

        # Adjust chain based on preferences
        if prefer_speed:
            chain = self._sort_by_latency(chain)
        elif prefer_quality:
            chain = self._sort_by_quality(chain)
        elif prefer_free:
            chain = self._sort_by_cost(chain)
        elif prefer_private:
            chain = [r for r in chain if r.startswith("ollama")] or chain

        # Try each model in chain
        for model_ref in chain:
            provider_name, model_id = self._parse_model_ref(model_ref)

            if provider_name not in self.providers:
                logger.debug(f"Provider {provider_name} not available — skip")
                continue

            logger.info(f"Trying {provider_name}/{model_id}...")
            response = self._call_provider(
                provider_name, model_id, messages, max_tokens, temperature
            )

            if response.success:
                self.stats["total_cost_usd"] += response.cost_usd
                self.stats["provider_usage"][provider_name] = (
                    self.stats["provider_usage"].get(provider_name, 0) + 1
                )
                response.model = model_id
                total_time = (time.perf_counter() - t_start) * 1000
                logger.info(
                    f"✅ {provider_name}/{model_id} — "
                    f"{response.latency_ms:.0f}ms — "
                    f"${response.cost_usd:.5f}"
                )
                return response
            else:
                logger.warning(f"❌ {provider_name}/{model_id}: {response.error}")

        # All failed
        self.stats["errors"] += 1
        return ModelResponse(
            text="All providers failed. Please check your API keys and connectivity.",
            model="none",
            provider="none",
            latency_ms=0,
            prompt_tokens=0,
            completion_tokens=0,
            cost_usd=0.0,
            error="All providers in fallback chain failed",
        )

    def _strip_think_tags(self, response: ModelResponse, model_config: dict) -> ModelResponse:
        """
        Extract <think>…</think> blocks from response text.
        Also handles unclosed <think> blocks (truncated responses).
        Applies when strip_think_tags: true in model config, OR when
        <think> tag is detected in the response (catches any model).
        """
        import re
        text = response.text

        # Auto-detect even if model config flag not set
        has_think = bool(re.search(r"<think>", text, re.IGNORECASE))
        if not has_think:
            return response

        # Extract closed <think>...</think> blocks
        closed_pattern = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
        think_blocks   = closed_pattern.findall(text)
        clean_text     = closed_pattern.sub("", text).strip()

        # Handle unclosed <think> block (truncated at token limit)
        unclosed = re.search(r"<think>(.*)", clean_text, re.DOTALL | re.IGNORECASE)
        if unclosed:
            think_blocks.append(unclosed.group(1).strip())
            clean_text = re.sub(r"<think>.*", "", clean_text, flags=re.DOTALL | re.IGNORECASE).strip()

        if think_blocks:
            response.think_text = "\n\n".join(b.strip() for b in think_blocks)
            response.text       = clean_text or "[Thinking complete — increase max tokens to see full response]"

        return response

    def _call_provider(
        self,
        provider_name: str,
        model_id: str,
        messages: list[Message],
        max_tokens: int,
        temperature: float,
    ) -> ModelResponse:
        provider = self.providers.get(provider_name)
        if not provider:
            return ModelResponse(
                text="", model=model_id, provider=provider_name,
                latency_ms=0, prompt_tokens=0, completion_tokens=0, cost_usd=0.0,
                error=f"Provider {provider_name} not initialized",
            )
        model_config = self._get_model_config(provider_name, model_id)

        # Qwen3: prepend /no_think to suppress runaway reasoning chain
        # This keeps thinking brief so there's room for actual output
        is_qwen = "qwen" in model_id.lower()
        if is_qwen and messages and messages[-1].role == "user":
            last = messages[-1]
            if not last.content.startswith("/no_think"):
                messages = list(messages)  # don't mutate caller's list
                messages[-1] = Message(role="user", content="/no_think\n" + last.content)
        response = provider.generate(
            messages=messages,
            model=model_id,
            max_tokens=max_tokens,
            temperature=temperature,
            model_config=model_config,
        )
        return self._strip_think_tags(response, model_config)

    def _sort_by_latency(self, chain: list[str]) -> list[str]:
        def get_latency(ref: str) -> int:
            p, m = self._parse_model_ref(ref)
            return self._get_model_config(p, m).get("latency_ms", 9999)
        return sorted(chain, key=get_latency)

    def _sort_by_quality(self, chain: list[str]) -> list[str]:
        # Quality heuristic: larger models first, then by provider priority
        quality_order = ["google", "openrouter", "groq", "ollama"]
        def quality_score(ref: str) -> int:
            p, _ = self._parse_model_ref(ref)
            return quality_order.index(p) if p in quality_order else 99
        return sorted(chain, key=quality_score)

    def _sort_by_cost(self, chain: list[str]) -> list[str]:
        def get_cost(ref: str) -> float:
            p, m = self._parse_model_ref(ref)
            cfg = self._get_model_config(p, m)
            return cfg.get("cost_per_1k_input", 0) + cfg.get("cost_per_1k_output", 0)
        return sorted(chain, key=get_cost)

    # ── Benchmark ─────────────────────────────────────────────────────

    def _get_benchmark_models(self) -> list[str]:
        """Return one representative model per available provider."""
        candidates = [
            "groq/llama-3.1-8b-instant",
            "groq/llama-3.3-70b-versatile",
            "groq/qwen/qwen3-32b",
            "groq/openai/gpt-oss-120b",
            "google/models/gemini-2.5-flash",
            "google/models/gemini-2.0-flash",
            "openrouter/deepseek/deepseek-v4-flash:free",
            "openrouter/nvidia/nemotron-3-super-120b-a12b:free",
            "openrouter/nousresearch/hermes-3-llama-3.1-405b:free",
            "ollama/llama3.2:1b",
        ]
        return [ref for ref in candidates
                if self._parse_model_ref(ref)[0] in self.providers]

    def benchmark(
        self,
        prompt: str,
        models: list[str] = None,
        max_tokens: int = 512,
        temperature: float = 0.7,
        timeout_seconds: float = 50.0,
    ) -> dict:
        """
        Run the same prompt against multiple models in parallel.
        Returns a structured comparison with per-model results and a summary.
        """
        if models is None:
            models = self._get_benchmark_models()

        if not models:
            return {
                "prompt": prompt,
                "results": [],
                "summary": {"error": "No providers available"},
            }

        messages = [Message(role="user", content=prompt)]
        t_start = time.perf_counter()

        def call_one(model_ref: str) -> dict:
            provider_name, model_id = self._parse_model_ref(model_ref)
            t0 = time.perf_counter()

            if provider_name not in self.providers:
                return {
                    "ref": model_ref,
                    "provider": provider_name,
                    "model": model_id,
                    "success": False,
                    "error": "Provider not available",
                    "latency_ms": 0,
                    "text": "",
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "cost_usd": 0.0,
                }

            resp = self._call_provider(provider_name, model_id, messages, max_tokens, temperature)
            return {
                "ref": model_ref,
                "provider": provider_name,
                "model": model_id,
                "success": resp.success,
                "error": resp.error,
                "latency_ms": resp.latency_ms,
                "text": resp.text,
                "prompt_tokens": resp.prompt_tokens,
                "completion_tokens": resp.completion_tokens,
                "cost_usd": resp.cost_usd,
            }

        results: list[dict] = []
        with ThreadPoolExecutor(max_workers=min(len(models), 12)) as pool:
            future_map = {pool.submit(call_one, ref): ref for ref in models}
            try:
                for future in as_completed(future_map, timeout=timeout_seconds):
                    try:
                        results.append(future.result())
                    except Exception as exc:
                        ref = future_map[future]
                        p, m = self._parse_model_ref(ref)
                        results.append({
                            "ref": ref, "provider": p, "model": m,
                            "success": False, "error": str(exc),
                            "latency_ms": 0, "text": "",
                            "prompt_tokens": 0, "completion_tokens": 0,
                            "cost_usd": 0.0,
                        })
            except FuturesTimeout:
                # Collect what we have; mark unfinished futures as timed out
                done_refs = {r["ref"] for r in results}
                for ref in models:
                    if ref not in done_refs:
                        p, m = self._parse_model_ref(ref)
                        results.append({
                            "ref": ref, "provider": p, "model": m,
                            "success": False, "error": "Timed out",
                            "latency_ms": round(timeout_seconds * 1000),
                            "text": "", "prompt_tokens": 0,
                            "completion_tokens": 0, "cost_usd": 0.0,
                        })

        total_ms = round((time.perf_counter() - t_start) * 1000, 1)
        successful = [r for r in results if r["success"]]

        # Compute winner badges
        fastest_ref    = min(successful, key=lambda r: r["latency_ms"])["ref"] if successful else None
        cheapest_ref   = min(successful, key=lambda r: r["cost_usd"])["ref"] if successful else None
        verbose_ref    = max(successful, key=lambda r: r["completion_tokens"])["ref"] if successful else None

        for r in results:
            r["badges"] = []
            if r["ref"] == fastest_ref:
                r["badges"].append("fastest")
            if r["ref"] == cheapest_ref:
                r["badges"].append("cheapest")
            if r["ref"] == verbose_ref:
                r["badges"].append("most_detailed")

        results.sort(key=lambda r: r["latency_ms"] if r["success"] else 999_999)

        summary = {
            "total_time_ms": total_ms,
            "models_tested": len(results),
            "models_succeeded": len(successful),
            "fastest_ref": fastest_ref,
            "cheapest_ref": cheapest_ref,
            "most_detailed_ref": verbose_ref,
        }

        logger.info(
            f"Benchmark complete — {len(successful)}/{len(results)} succeeded "
            f"in {total_ms:.0f}ms wall-clock"
        )
        return {"prompt": prompt, "results": results, "summary": summary}

    # ─────────────────────────────────────────────────────────────────

    def get_stats(self) -> dict:
        return {**self.stats, "providers_online": list(self.providers.keys())}

    def list_models(self) -> dict:
        """Return all available models grouped by provider."""
        result = {}
        for provider_name, provider_cfg in self.config.get("providers", {}).items():
            if provider_name in self.providers:
                result[provider_name] = list(provider_cfg.get("models", {}).keys())
        return result

    def recommend_for_task(self, task: str) -> list[dict]:
        """Return top 3 recommended models for a given task."""
        chain = self._get_fallback_chain(task)[:3]
        recommendations = []
        for ref in chain:
            p, m = self._parse_model_ref(ref)
            cfg = self._get_model_config(p, m)
            recommendations.append({
                "provider": p,
                "model": m,
                "latency_ms": cfg.get("latency_ms", "?"),
                "cost_per_1k": cfg.get("cost_per_1k_input", 0),
                "strengths": cfg.get("strengths", []),
                "available": p in self.providers,
            })
        return recommendations
