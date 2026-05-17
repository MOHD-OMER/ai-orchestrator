"""cli/chat.py — Terminal chat interface for the AI Orchestrator."""

import os, sys, json
sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

from core.orchestrator import Orchestrator
from core.task_classifier import classify_with_confidence

COLORS = {
    "reset": "\033[0m", "bold": "\033[1m",
    "purple": "\033[35m", "cyan": "\033[36m",
    "green": "\033[32m", "yellow": "\033[33m",
    "red": "\033[31m", "gray": "\033[90m",
    "blue": "\033[34m",
}

def c(text, color): return f"{COLORS.get(color,'')}{text}{COLORS['reset']}"

BANNER = f"""
{c('╔══════════════════════════════════════════╗', 'purple')}
{c('║      AI ORCHESTRATOR  v1.0               ║', 'purple')}
{c('║  Groq · Google · OpenRouter · Ollama     ║', 'purple')}
{c('╚══════════════════════════════════════════╝', 'purple')}
"""

HELP = f"""
{c('Commands:', 'cyan')}
  {c('/help', 'yellow')}              Show this help
  {c('/models', 'yellow')}            List all available models
  {c('/stats', 'yellow')}             Show usage statistics
  {c('/task <type>', 'yellow')}       Force task type (coding/math/reasoning...)
  {c('/provider <p> <m>', 'yellow')}  Force specific provider and model
  {c('/speed', 'yellow')}             Prefer fastest model
  {c('/quality', 'yellow')}           Prefer best quality model
  {c('/free', 'yellow')}              Prefer free models only
  {c('/private', 'yellow')}           Force local Ollama (data stays on device)
  {c('/clear', 'yellow')}             Clear conversation history
  {c('/recommend <task>', 'yellow')}  Show best models for a task
  {c('/exit', 'yellow')}              Quit

{c('Task types:', 'cyan')}
  simple_qa · fast_response · complex_reasoning · coding
  math · long_document · summarization · creative_writing
  arabic · vision · private_sensitive · best_quality
"""

def print_response(resp, task_info):
    print()
    provider_color = {"groq":"green","google":"blue","openrouter":"yellow","ollama":"purple"}.get(resp.provider,"gray")
    print(c(f"  [{resp.provider}/{resp.model}]", provider_color), end="  ")
    print(c(f"{resp.latency_ms:.0f}ms", "gray"), end="  ")
    print(c(f"task:{task_info}", "gray"), end="  ")
    cost = "free" if resp.cost_usd == 0 else f"${resp.cost_usd:.5f}"
    print(c(cost, "gray"))
    print()
    print(f"  {resp.text}")
    print()

def main():
    print(BANNER)
    print(c("  Initializing providers...", "gray"))

    orch = Orchestrator()
    online = orch.get_stats()["providers_online"]
    print(c(f"  Online: {', '.join(online)}", "green"))
    print(c(f"  Type /help for commands\n", "gray"))

    history = []
    # Persistent flags
    prefer_speed = False
    prefer_quality = False
    prefer_free = False
    prefer_private = False
    task_override = None
    provider_override = None
    model_override = None

    while True:
        try:
            user_input = input(c("You › ", "cyan")).strip()
        except (EOFError, KeyboardInterrupt):
            print(c("\n  Goodbye!", "purple"))
            break

        if not user_input:
            continue

        # ── Commands ──────────────────────────────────────────────────
        if user_input == "/exit":
            print(c("  Goodbye!", "purple"))
            break

        elif user_input == "/help":
            print(HELP)

        elif user_input == "/clear":
            history = []
            print(c("  History cleared.", "green"))

        elif user_input == "/stats":
            stats = orch.get_stats()
            print(c("\n  Usage Statistics:", "cyan"))
            print(f"    Total requests : {stats['total_requests']}")
            print(f"    Total cost     : ${stats['total_cost_usd']:.5f}")
            print(f"    Errors         : {stats['errors']}")
            print(f"    Provider usage : {json.dumps(stats['provider_usage'], indent=2)}")
            print(f"    Task breakdown : {json.dumps(stats['task_distribution'], indent=2)}\n")

        elif user_input == "/models":
            models = orch.list_models()
            print(c("\n  Available Models:", "cyan"))
            for provider, mlist in models.items():
                print(c(f"\n  {provider.upper()}", "yellow"))
                for m in mlist:
                    print(f"    • {m}")
            print()

        elif user_input.startswith("/recommend "):
            task = user_input.split(" ", 1)[1].strip()
            recs = orch.recommend_for_task(task)
            print(c(f"\n  Top models for '{task}':", "cyan"))
            for i, r in enumerate(recs, 1):
                avail = c("✅", "green") if r["available"] else c("❌", "red")
                print(f"    {i}. {avail} {r['provider']}/{r['model']}")
                print(c(f"       {r['latency_ms']}ms · {r['strengths']}", "gray"))
            print()

        elif user_input.startswith("/task "):
            task_override = user_input.split(" ", 1)[1].strip()
            print(c(f"  Task locked to: {task_override}", "green"))

        elif user_input.startswith("/provider "):
            parts = user_input.split()
            if len(parts) >= 3:
                provider_override, model_override = parts[1], parts[2]
                print(c(f"  Provider locked: {provider_override}/{model_override}", "green"))
            else:
                print(c("  Usage: /provider <provider> <model>", "red"))

        elif user_input == "/speed":
            prefer_speed = not prefer_speed
            prefer_quality = prefer_free = False
            print(c(f"  Speed mode: {'ON' if prefer_speed else 'OFF'}", "green"))

        elif user_input == "/quality":
            prefer_quality = not prefer_quality
            prefer_speed = prefer_free = False
            print(c(f"  Quality mode: {'ON' if prefer_quality else 'OFF'}", "green"))

        elif user_input == "/free":
            prefer_free = not prefer_free
            prefer_speed = prefer_quality = False
            print(c(f"  Free-only mode: {'ON' if prefer_free else 'OFF'}", "green"))

        elif user_input == "/private":
            prefer_private = not prefer_private
            print(c(f"  Private mode (Ollama only): {'ON' if prefer_private else 'OFF'}", "green"))

        elif user_input == "/reset":
            prefer_speed = prefer_quality = prefer_free = prefer_private = False
            task_override = provider_override = model_override = None
            print(c("  All modes reset.", "green"))

        # ── Regular message ───────────────────────────────────────────
        else:
            clf = classify_with_confidence(user_input)
            task_display = task_override or clf["task"]
            conf = clf.get("confidence", "")

            print(c(f"  [{task_display} · {conf}]", "gray"), end=" ", flush=True)

            resp = orch.chat(
                message=user_input,
                history=history,
                task_override=task_override,
                provider_override=provider_override,
                model_override=model_override,
                prefer_speed=prefer_speed,
                prefer_quality=prefer_quality,
                prefer_free=prefer_free,
                prefer_private=prefer_private,
            )

            if resp.success:
                history.append({"role": "user", "content": user_input})
                history.append({"role": "assistant", "content": resp.text})
                # Keep last 10 turns
                if len(history) > 20:
                    history = history[-20:]
                print_response(resp, task_display)
            else:
                print(c(f"\n  Error: {resp.error}\n", "red"))

if __name__ == "__main__":
    main()
