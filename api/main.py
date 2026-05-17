"""api/main.py — FastAPI backend for AI Orchestrator."""

import os, sys, logging
sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Optional
from pathlib import Path

from core.orchestrator import Orchestrator
from core.task_classifier import classify_with_confidence

logging.basicConfig(level=logging.INFO)

app = FastAPI(title="AI Orchestrator API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

STATIC = Path(__file__).parent.parent / "dashboard"
if STATIC.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")

# Init orchestrator once at startup
orch = Orchestrator()


# ── Schemas ───────────────────────────────────────────────────────────
class ChatRequest(BaseModel):
    message: str
    history: Optional[list[dict]] = []
    task_override: Optional[str] = None
    provider_override: Optional[str] = None
    model_override: Optional[str] = None
    prefer_speed: bool = False
    prefer_quality: bool = False
    prefer_free: bool = False
    prefer_private: bool = False
    max_tokens: int = 4096
    temperature: float = 0.7


class ChatResponse(BaseModel):
    text: str
    model: str
    provider: str
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    task_detected: str
    confidence: str
    error: Optional[str] = None
    think_text: Optional[str] = None   # reasoning chain (Qwen etc.)


class BenchmarkRequest(BaseModel):
    prompt: str
    models: Optional[list[str]] = None   # None → auto-select all available
    max_tokens: int = 512
    temperature: float = 0.7
    timeout_seconds: float = 50.0


# ── Routes ─────────────────────────────────────────────────────────────
@app.get("/")
async def serve_dashboard():
    index = STATIC / "index.html"
    if index.exists():
        return HTMLResponse(index.read_text(encoding="utf-8"))
    return {"message": "AI Orchestrator API", "docs": "/docs", "health": "/health"}


@app.get("/health")
async def health():
    stats = orch.get_stats()
    return {"status": "ok", "providers_online": stats["providers_online"]}


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    clf = classify_with_confidence(req.message)
    resp = orch.chat(
        message=req.message,
        history=req.history,
        task_override=req.task_override,
        provider_override=req.provider_override,
        model_override=req.model_override,
        prefer_speed=req.prefer_speed,
        prefer_quality=req.prefer_quality,
        prefer_free=req.prefer_free,
        prefer_private=req.prefer_private,
        max_tokens=req.max_tokens,
        temperature=req.temperature,
    )
    return ChatResponse(
        text=resp.text,
        model=resp.model,
        provider=resp.provider,
        latency_ms=resp.latency_ms,
        prompt_tokens=resp.prompt_tokens,
        completion_tokens=resp.completion_tokens,
        cost_usd=resp.cost_usd,
        task_detected=clf["task"],
        confidence=clf.get("confidence", ""),
        error=resp.error,
        think_text=resp.think_text,
    )


@app.get("/models")
async def list_models():
    return orch.list_models()


@app.get("/stats")
async def get_stats():
    return orch.get_stats()


@app.get("/recommend/{task}")
async def recommend(task: str):
    return orch.recommend_for_task(task)


@app.get("/classify")
async def classify(message: str):
    return classify_with_confidence(message)


@app.post("/benchmark")
async def run_benchmark(req: BenchmarkRequest):
    """
    Run the same prompt against multiple models in parallel.
    Returns per-model results + a summary with winner badges.
    """
    import asyncio
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(
        None,
        lambda: orch.benchmark(
            prompt=req.prompt,
            models=req.models,
            max_tokens=req.max_tokens,
            temperature=req.temperature,
            timeout_seconds=req.timeout_seconds,
        ),
    )
    return result


@app.get("/benchmark/models")
async def benchmark_model_list():
    """Return the default model list that would be used in a benchmark run."""
    return {"models": orch._get_benchmark_models()}


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8001))
    uvicorn.run("api.main:app", host="0.0.0.0", port=port)
