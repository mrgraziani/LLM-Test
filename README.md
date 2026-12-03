# LLM Tool-Calling Microservice

> **Note:** This repository is a proof-of-concept / test case exploring deterministic LLM integration patterns.

A local, production-oriented backend service demonstrating how to integrate Large Language Models (LLMs) safely and predictably into classic backend architectures, built around a sample **e-commerce domain** (`customers`, `products`, `orders`).

Instead of relying on heavy abstractions, this project focuses on core engineering patterns: **structured outputs**, **safe tool calling**, **full observability**, and **automated evaluations**.

## Tech Stack

- **Backend:** Python (FastAPI, Pydantic v2, OpenAI Python SDK)
- **LLM Runtime:** Native Ollama on macOS (Metal GPU acceleration, OpenAI-compatible API) running open-weights models (e.g., `qwen2.5:7b`)
- **Database:** PostgreSQL (seeded e-commerce schema: `customers`, `products`, `orders`)
- **Observability & Tracing:** Structured JSON logging (from Phase 1) + Langfuse (self-hosted via optional Docker Compose profile)
- **Infrastructure:** Docker & Docker Compose

## Architecture & Roadmap

- [x] **Phase 1: Local Infrastructure, Domain Seed & Provider-Agnostic Client**
  - `docker-compose.yml` running PostgreSQL with a reproducible e-commerce seed (`customers`, `products`, `orders`), plus an optional Langfuse profile (`--profile observability`).
  - OpenAI SDK integration pointing to native Ollama, allowing seamless switching to cloud providers via environment variables.
  - Baseline structured JSON logging (`request_id`, latency, token usage).

- [x] **Phase 2: Structured Outputs & Resilience**
  - Strict JSON Schema enforcement backed by server-side Pydantic v2 validation (`temperature=0` for low variance, without assuming absolute determinism).
  - Separate retry strategies: exponential backoff for transient transport failures (`429`, `5xx`, timeouts), and bounded repair retries that feed schema validation errors back to the model.

- [ ] **Phase 3: Safe Tool Calling**
  - Controlled agent loop with a strict `max_steps` cap and a closed set of domain-specific tools (e.g., `get_order_by_id`, `search_products`, `list_customer_orders`) — no arbitrary SQL generation.
  - Defense-in-depth at the database layer: read-only PostgreSQL role (`SELECT` only), parameterized queries, enforced row `LIMIT`, and low `statement_timeout`.

- [ ] **Phase 4: Full Observability & Automated Evals**
  - End-to-end request tracing in Langfuse (prompts, tool calls, DB latency, LLM latency, token usage).
  - Automated `pytest` evaluation pipeline running against an e-commerce Golden Set to measure accuracy and catch regressions across prompt or model changes.

## Getting Started

### Prerequisites

- **macOS** with **Ollama** installed natively (for Metal GPU acceleration)
- **Docker** & **Docker Compose**
- **Python 3.11+**

### 1. Start Native Ollama & Pull Model

```bash
brew install ollama
ollama serve
# In another terminal:
ollama pull qwen2.5:7b
```

### 2. Configure Environment & Start PostgreSQL

```bash
cp .env.example .env
docker compose up -d
```

PostgreSQL automatically initializes the `ecommerce` schema (`customers`, `products`, `orders`, `order_items`), the deterministic seed data, the read-only role `llm_readonly`, and a separate `langfuse` database.

> To also start the optional **Langfuse v3** observability stack (`http://localhost:3000`):
> ```bash
> docker compose --profile observability up -d
> ```

### 3. Install Python Dependencies & Run FastAPI

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
uvicorn app.main:app --reload
```

### 4. Smoke Test

```bash
curl -s http://localhost:8000/health | jq
curl -s -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Reply with exactly one word: ready"}' | jq
curl -s -X POST http://localhost:8000/triage \
  -H "Content-Type: application/json" \
  -d '{"message": "Hi, where is my order ORD-1002? I need it urgently!"}' | jq
```

### Switching to a Cloud Provider

Update `.env` without changing any application code:

```env
LLM_BASE_URL=https://api.openai.com/v1
LLM_API_KEY=sk-...
LLM_MODEL=gpt-4o-mini
```

## Testing & Quality Checks

Tests are split into **fast offline unit tests** (default) and **opt-in live LLM evaluation tests** (`@pytest.mark.live_llm`). Make sure your virtual environment is active (`source .venv/bin/activate`).

- **Offline unit tests only** *(default — fast, no Ollama or Docker required)*:
  ```bash
  pytest -v
  ```
- **Single test file** *(e.g., Phase 1 or Phase 2 only)*:
  ```bash
  pytest tests/test_phase1.py -v
  pytest tests/test_phase2.py -v
  ```
- **Live LLM eval tests only** *(requires native Ollama running via `ollama serve` with `qwen2.5:7b` pulled)*:
  ```bash
  pytest -m live_llm -v
  ```
- **Full suite — unit + live LLM tests together** *(requires `ollama serve` running)*:
  ```bash
  pytest -m "" -v
  ```
- **Linter (Ruff):**
  ```bash
  ruff check .
  ```
