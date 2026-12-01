# LLM Tool-Calling Microservice

> **Note:** This repository is a proof-of-concept / test case exploring deterministic LLM integration patterns.

A local, production-oriented backend service demonstrating how to integrate Large Language Models (LLMs) safely and deterministically into classic backend architectures.

Instead of relying on heavy abstractions, this project focuses on core engineering patterns: **structured outputs**, **safe tool calling**, **full observability**, and **automated evaluations**.

## Tech Stack

- **LLM Runtime:** Ollama (OpenAI-compatible API) running open-weights models (e.g., `qwen2.5:7b`)
- **Database:** PostgreSQL
- **Observability & Tracing:** Langfuse (self-hosted)
- **Infrastructure:** Docker & Docker Compose
- **Backend:** `[Python (FastAPI) / Go]` *(TBD)*

## Architecture & Roadmap

- [ ] **Phase 1: Local Infrastructure & Provider-Agnostic Client**
  - Single-command local setup via `docker-compose.yml` (Ollama, PostgreSQL, Langfuse).
  - OpenAI SDK integration pointing to local Ollama, allowing seamless switching to cloud providers via environment variables.

- [ ] **Phase 2: Structured Outputs & Resilience**
  - Strict JSON Schema enforcement on LLM responses (`temperature=0`).
  - Retry policies with exponential backoff and validation error handling.

- [ ] **Phase 3: Safe Tool Calling**
  - Controlled agent loop executing read-only, parameterized queries against PostgreSQL.
  - Strict contract layer preventing arbitrary SQL generation or hallucinated data.

- [ ] **Phase 4: Observability & Automated Evals**
  - End-to-end request tracing in Langfuse (prompts, tool calls, DB latency, LLM latency, token usage).
  - Automated evaluation pipeline running against a Golden Set to measure accuracy across prompt or model changes.

## Getting Started

*Setup instructions and `docker compose up` commands will be added in Phase 1.*
