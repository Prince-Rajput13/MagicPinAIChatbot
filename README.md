# Vera AI Merchant & Customer Engagement Bot (magicpin AI Challenge)

A stateful, 4-context WhatsApp engagement assistant built to outperform production Vera across specificity, grounding, category voice, contrarian judgment, and multi-turn replay handling.

## Architecture

1. **4-Context Grounding & Strategy (`vera/grounding.py`)**
   - Normalizes `CategoryContext`, `MerchantContext`, `TriggerContext`, and optional `CustomerContext`.
   - Computes verified cross-context deltas (e.g., merchant CTR vs. category peer benchmark, digest source matching, customer cohort linkage) and encodes contrarian domain rules (e.g., advising delivery-only on weekend IPL matches instead of dine-in promos; protecting gym ad spend during expected Apr–Jun seasonal dips).
   - Builds an explicit allowed-numbers whitelist from pushed contexts.

2. **Versioned Composer + Repair Loop (`vera/composer.py`, `vera/prompts.py`, `vera/validator.py`)**
   - Supports OpenAI, Anthropic, Gemini, DeepSeek, Groq, OpenRouter, and Ollama (`temperature=0`), plus a zero-hallucination deterministic fallback if no LLM key is set or an upstream call approaches timeout.
   - Post-LLM deterministic validator (<5 ms) checks for URLs, category `vocab_taboo`/`taboos`, internal jargon leaks, verbatim repetition, and ungrounded numbers, triggering a 1-shot targeted repair before returning.

3. **Hybrid Multi-Turn Reply State Machine (`vera/reply_engine.py`)**
   - **Auto-reply escalation**: detects WhatsApp Business canned auto-replies and repeated messages (1st → brief owner prompt, 2nd → `wait` 24h, 3rd+ → `end`).
   - **Intent transition lock**: detects commitment (*"let's do it"*, *"judna hai"*, *"yes please"*) and forbids further qualifying questions, switching straight to action execution.
   - **Hostility / Opt-out**: exits immediately (`action: "end"`) and suppresses future triggers for that merchant.
   - **Off-topic curveballs**: politely declines unrelated asks (e.g., GST filing) and pivots back to the active trigger.

4. **HTTP API Contract (`bot.py`)**
   - `GET /v1/healthz`
   - `GET /v1/metadata`
   - `POST /v1/context` (idempotent on `(scope, context_id, version)` with `409 stale_version` and atomic version replacement)
   - `POST /v1/tick` (restraint filtering, urgency ranking, concurrent composition within 24s timeout guard)
   - `POST /v1/reply`
   - `POST /v1/teardown` (clears in-memory state)

## Quick Start (Local)

```bash
pip install -r requirements.txt
cp .env.example .env   # set LLM_PROVIDER and LLM_API_KEY (or use deterministic mode)
uvicorn bot:app --host 0.0.0.0 --port 8080 --workers 1
```

Run tests:

```bash
pytest tests -v
```

## Deployment (Public Base URL Submission)

Deploy the `Dockerfile` on any always-on container host (Railway, Fly.io, Render Starter, or Cloud VM) with `--workers 1` and **no scale-to-zero**. Submit the root base URL without `/v1` or a trailing slash (e.g. `https://your-app.up.railway.app`).
