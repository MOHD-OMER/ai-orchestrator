# 🤖 AI Orchestrator

<div align="center">

**A smart multi-provider AI router that automatically selects the best model for every request**

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat&logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111+-009688?style=flat&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Groq](https://img.shields.io/badge/Groq-8_models-6C63FF?style=flat)](https://groq.com)
[![Google](https://img.shields.io/badge/Google_Gemini-4_models-4285F4?style=flat&logo=google&logoColor=white)](https://aistudio.google.com)
[![OpenRouter](https://img.shields.io/badge/OpenRouter-6_free_models-FF6B35?style=flat)](https://openrouter.ai)
[![Ollama](https://img.shields.io/badge/Ollama-local_private-34D399?style=flat)](https://ollama.com)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat)](LICENSE)

[Features](#-features) • [Screenshots](#-screenshots) • [Quick Start](#-quick-start) • [Models](#-supported-models) • [API](#-api-reference) • [Deploy](#-deployment)

</div>

---

## 🎯 What Is This?

AI Orchestrator routes every message to the **optimal AI model** across 4 providers automatically. It classifies your task (coding, math, reasoning, summarization, private, Arabic, etc.) and picks the best model based on speed, quality, cost, and privacy — with automatic fallback if a model fails.

**No more manually switching between AI tools.** One interface, 17+ models, smart routing.

---

## ✨ Features

| Feature | Description |
|---|---|
| 🧠 **Smart Auto-Routing** | Task classifier across 10 categories picks the optimal model |
| ⚡ **Benchmark Mode** | Fire the same prompt at all models simultaneously, cards populate live |
| 🔄 **Automatic Fallback** | If primary model fails, next in chain tried automatically |
| 🔒 **Private Mode** | Sensitive data routed to local Ollama — never leaves your machine |
| 💰 **Free-Only Mode** | Restricts routing to zero-cost models only |
| 🧠 **Reasoning Chains** | Qwen3 `<think>` blocks extracted and shown as collapsible toggle |
| 📊 **Live Session Stats** | Cost, avg latency, tokens tracked per session |
| 🌐 **Web Dashboard** | Dark-mode UI with Chat + Benchmark tabs |
| 💻 **CLI Interface** | Full terminal chat with slash commands |
| 📡 **REST API** | FastAPI backend with `/chat`, `/benchmark`, `/models`, `/stats` |

---

## 🖼️ Screenshots

### Chat Tab — Smart Routing
*Auto-routes coding questions to Qwen3-32b, summarization to Gemini 2.5 Flash*

![Chat Tab](docs/screenshots/chat.png)

### Benchmark Tab — Live Parallel Comparison
*10 models fired simultaneously — cards populate as each responds*

![Benchmark Running](docs/screenshots/benchmark-running.png)

### Benchmark Results + Winner Badges
*⚡ Fastest · 💰 Cheapest · 📝 Most Detailed — sidebar shows wall-clock time*

![Benchmark Results](docs/screenshots/benchmark-results.png)

### Reasoning Chain Toggle
*Qwen3's `<think>` chain collapsed by default — click to expand 600+ words of reasoning*

![Think Toggle](docs/screenshots/think-toggle.png)

### CLI Interface
*`/models`, `/speed`, `/private`, `/recommend` and more*

![CLI](docs/screenshots/cli.png)

> 📸 Add your own screenshots to `docs/screenshots/` — name them as above.

---

## 🚀 Quick Start

### 1. Clone
```bash
git clone https://github.com/YOUR_USERNAME/ai-orchestrator.git
cd ai-orchestrator
```

### 2. Virtual environment
```bash
python -m venv venv
source venv/bin/activate      # Mac / Linux
venv\Scripts\activate         # Windows
```

### 3. Install
```bash
pip install -r requirements.txt
```

### 4. API Keys
```bash
cp .env.example .env
```

Open `.env` and fill in your keys:
```env
GROQ_API_KEY=gsk_xxxxxxxxxxxxxxxxxxxxxxxxxxxx
GOOGLE_API_KEY=AIzaSyxxxxxxxxxxxxxxxxxxxxxxxxx
OPENROUTER_API_KEY=sk-or-v1-xxxxxxxxxxxxxxxxxxxxxxxx
```

| Provider | Free? | Sign Up |
|---|---|---|
| Groq | ✅ No credit card | [console.groq.com](https://console.groq.com) |
| Google Gemini | ✅ Free tier | [aistudio.google.com](https://aistudio.google.com) |
| OpenRouter | ✅ Free `:free` models | [openrouter.ai](https://openrouter.ai) |
| Ollama | ✅ Local only | [ollama.com/download](https://ollama.com/download) |

> You don't need all four. Any single key works.

### 5. Start server
```bash
uvicorn api.main:app --host 0.0.0.0 --port 8001 --reload
```

### 6. Open browser
```
http://localhost:8001
```

---

## 🤖 Supported Models (17+)

### ⚡ Groq — Ultra-fast inference

| Model | Avg Latency | Best For |
|---|---|---|
| `llama-3.1-8b-instant` | 127ms | Speed, simple Q&A |
| `llama-3.3-70b-versatile` | 267ms | Quality, reasoning, writing |
| `llama-4-scout-17b` | 143ms | Balanced, efficient |
| `qwen3-32b` | 137ms | Math, coding, multilingual |
| `gpt-oss-120b` | 161ms | Quality, complex tasks |
| `gpt-oss-20b` | 129ms | Speed + quality balance |
| `allam-2-7b` | 99ms | Arabic language |

### 🔷 Google Gemini — 1M token context

| Model | Context | Best For |
|---|---|---|
| `gemini-2.5-flash` | 1M | Best free quality, long docs |
| `gemini-2.0-flash` | 1M | Speed + multimodal |
| `gemini-3-flash-preview` | 1M | Latest, reasoning |
| `gemini-2.5-flash-lite` | 1M | Ultra-fast, high volume |

### 🟠 OpenRouter — Free 100B+ models

| Model | Params | Best For |
|---|---|---|
| `deepseek-v4-flash:free` | — | Deep reasoning, coding |
| `nemotron-3-super-120b:free` | 120B | Quality free, large context |
| `hermes-3-llama-405b:free` | 405B | Best free quality overall |
| `gemma-4-31b:free` | 31B | General purpose |
| `llama-3.3-70b:free` | 70B | Instruction following |

### 🟢 Ollama — Local / Private

| Model | RAM Required | Best For |
|---|---|---|
| `llama3.2:1b` | ~1.3GB | Private data, offline use |

---

## 🧠 Smart Routing Logic

```
User message → Task Classifier → Fallback Chain → Best Model
```

| Task Detected | Primary Model | Fallback |
|---|---|---|
| `coding` | `groq/qwen3-32b` | `openrouter/deepseek` |
| `math` | `groq/qwen3-32b` | `openrouter/deepseek` |
| `complex_reasoning` | `groq/qwen3-32b` | `google/gemini-3-flash` |
| `summarization` | `google/gemini-2.5-flash` | `groq/llama-3.3-70b` |
| `long_document` | `google/gemini-2.5-flash` | `google/gemini-2.0-flash` |
| `arabic` | `groq/allam-2-7b` | `groq/qwen3-32b` |
| `creative_writing` | `groq/llama-3.3-70b` | `openrouter/hermes-405b` |
| `private_sensitive` | `ollama/llama3.2:1b` | — |
| `simple_qa` | `groq/llama-3.1-8b-instant` | `groq/allam-2-7b` |

---

## ⚡ Benchmark Mode

1. Click **⚡ Benchmark** in the nav bar
2. Enter a prompt or pick a preset pill
3. Select models (offline providers auto-disabled)
4. Adjust max tokens via sidebar slider
5. Click **Run Benchmark** — cards appear immediately, fill live

**Winner badges auto-assigned after all models respond:**
- ⚡ **Fastest** — lowest latency
- 💰 **Cheapest** — $0 or lowest cost
- 📝 **Most Detailed** — highest completion token count

Latency bars scale relative to the slowest successful model.

---

## 🖥️ CLI

```bash
python cli/chat.py
```

| Command | What it does |
|---|---|
| `/help` | Show all commands |
| `/models` | List all online models |
| `/stats` | Session stats |
| `/speed` | Speed priority mode |
| `/quality` | Quality priority mode |
| `/free` | Free models only |
| `/private` | Local Ollama only |
| `/provider groq llama-3.1-8b-instant` | Force specific model |
| `/task coding` | Override task detection |
| `/recommend coding` | Best models for a task |
| `/clear` | Clear history |
| `/exit` | Quit |

---

## 📡 API Reference

### `GET /health`
```json
{ "status": "ok", "providers_online": ["groq", "google", "openrouter"] }
```

### `POST /chat`
```json
{
  "message": "Write bubble sort in Python",
  "prefer_speed": false,
  "prefer_quality": false,
  "prefer_free": false,
  "prefer_private": false,
  "provider_override": null,
  "model_override": null,
  "max_tokens": 4096
}
```
**Response includes:** `text`, `think_text`, `provider`, `model`, `latency_ms`, `cost_usd`, `task_detected`

### `POST /benchmark`
```json
{
  "prompt": "Explain recursion simply",
  "max_tokens": 512
}
```

### `GET /models` — all configured models
### `GET /classify?message=...` — task detection only, no model call
### `GET /docs` — Swagger UI

---

## 🏗️ Architecture

```
ai-orchestrator/
├── api/main.py              # FastAPI — all endpoints
├── cli/chat.py              # Terminal interface
├── core/
│   ├── orchestrator.py      # Routing + benchmark + think-tag stripping
│   └── task_classifier.py   # Regex classifier (10 task categories)
├── providers/
│   ├── base.py              # ModelResponse dataclass + BaseProvider ABC
│   ├── groq.py              # Groq SDK
│   ├── google.py            # Google GenAI SDK
│   ├── openrouter.py        # OpenAI-compatible client
│   └── ollama.py            # Ollama REST client
├── config/models.yaml       # Model configs + routing rules
├── dashboard/index.html     # Single-file web UI
└── render.yaml              # Render deployment config
```

---

## 🌐 Deployment

### Render (Free)

1. Push this repo to GitHub
2. Go to [render.com](https://render.com) → **New** → **Web Service**
3. Connect your GitHub repo — Render auto-detects `render.yaml`
4. Add environment variables in **Render Dashboard → Environment**:
   ```
   GROQ_API_KEY        → gsk_xxx...
   GOOGLE_API_KEY      → AIzaSy...
   OPENROUTER_API_KEY  → sk-or-v1-...
   ```
5. Click **Deploy** — live in ~2 minutes

Your URL: `https://ai-orchestrator-xxxx.onrender.com`

> **Note:** Ollama (local) is unavailable on Render. The 3 cloud providers work fully. Free tier has a ~30s cold start after 15min idle.

### Update dashboard URL after deploying

In `dashboard/index.html`, find and update:
```javascript
const API = 'https://ai-orchestrator-xxxx.onrender.com';
```

---

## 📤 Push to GitHub

```bash
git init
git add .
git commit -m "feat: AI Orchestrator v1.0 — 17 models, benchmark mode, smart routing"
git remote add origin https://github.com/YOUR_USERNAME/ai-orchestrator.git
git branch -M main
git push -u origin main
```

---

## 🔧 Troubleshooting

| Problem | Fix |
|---|---|
| Provider offline | Check `.env` — no spaces or quotes around key values |
| `UnicodeDecodeError` on Windows | Already fixed — YAML uses `encoding='utf-8'` |
| Qwen shows raw `<think>` | Already fixed — auto-stripped, shown as collapsible toggle |
| Ollama: insufficient RAM | Pull `llama3.2:1b` (needs 1.3GB RAM) instead of 3b |
| Benchmark stuck loading | Model timed out (50s) — auto-marked as failed |
| Render cold start slow | Normal on free tier — first request after idle ~30s |

---

## 🛣️ Roadmap

- [ ] Streaming responses (SSE)
- [ ] Persistent stats (SQLite)
- [ ] Conversation history export (Markdown / JSON)
- [ ] Model health monitor on startup
- [ ] Vision input in dashboard
- [ ] Cost budget alerts

---

## 📄 License

MIT — use it, fork it, build on it.

---

<div align="center">

**Built with** ⚡ Groq · 🔷 Google Gemini · 🟠 OpenRouter · 🟢 Ollama

[⬆ Back to top](#-ai-orchestrator)

</div>
