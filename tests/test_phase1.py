import json
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient
from openai import APIConnectionError

from app.config import Settings
from app.llm import LLMClient, LLMCompletionResult, TokenUsage
from app.logging import JsonFormatter, request_id_ctx
from app.main import create_app


def test_settings_defaults_and_provider_override(monkeypatch: pytest.MonkeyPatch) -> None:
    defaults = Settings(_env_file=None)
    assert defaults.llm_base_url == "http://localhost:11434/v1"
    assert defaults.llm_model == "qwen2.5:7b"

    monkeypatch.setenv("LLM_BASE_URL", "https://api.openai.com/v1")
    monkeypatch.setenv("LLM_API_KEY", "sk-test-key")
    monkeypatch.setenv("LLM_MODEL", "gpt-4o-mini")

    overridden = Settings(_env_file=None)
    assert overridden.llm_base_url == "https://api.openai.com/v1"
    assert overridden.llm_api_key == "sk-test-key"
    assert overridden.llm_model == "gpt-4o-mini"


def test_json_formatter_includes_request_id_and_extra_fields() -> None:
    formatter = JsonFormatter()
    token = request_id_ctx.set("req-123")
    try:
        record = logging.LogRecord(
            name="app.llm",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="llm.completion",
            args=(),
            exc_info=None,
        )
        record.latency_ms = 42.5
        record.total_tokens = 128
        raw = formatter.format(record)
    finally:
        request_id_ctx.reset(token)

    parsed = json.loads(raw)
    assert parsed["level"] == "INFO"
    assert parsed["message"] == "llm.completion"
    assert parsed["request_id"] == "req-123"
    assert parsed["latency_ms"] == 42.5
    assert parsed["total_tokens"] == 128
    assert "timestamp" in parsed


def test_llm_client_complete_returns_usage_and_logs(caplog: pytest.LogCaptureFixture) -> None:
    fake_response = SimpleNamespace(
        model="qwen2.5:7b",
        choices=[SimpleNamespace(message=SimpleNamespace(content="Hello from Ollama"))],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )
    create_mock = AsyncMock(return_value=fake_response)
    fake_openai = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create_mock)),
        close=AsyncMock(),
    )

    settings = Settings(_env_file=None)
    client = LLMClient(settings, client=fake_openai)  # type: ignore[arg-type]

    import asyncio

    with caplog.at_level(logging.INFO, logger="app.llm"):
        result = asyncio.run(
            client.complete("Say hi", system_prompt="Be concise", temperature=0.0)
        )

    assert result.model == "qwen2.5:7b"
    assert result.content == "Hello from Ollama"
    assert result.latency_ms >= 0.0
    assert result.usage == TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15)

    create_mock.assert_awaited_once_with(
        model="qwen2.5:7b",
        messages=[
            {"role": "system", "content": "Be concise"},
            {"role": "user", "content": "Say hi"},
        ],
        temperature=0.0,
    )
    assert any(rec.message == "llm.completion" for rec in caplog.records)


def test_health_endpoint_ok_and_degraded(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(_env_file=None)
    stub_llm = SimpleNamespace(complete=AsyncMock(), close=AsyncMock())
    app = create_app(settings=settings, llm_client=stub_llm)  # type: ignore[arg-type]

    monkeypatch.setattr("app.main.check_database_health", AsyncMock(return_value=True))
    with TestClient(app) as client:
        resp = client.get("/health", headers={"X-Request-ID": "trace-health-1"})
        assert resp.status_code == 200
        assert resp.headers["X-Request-ID"] == "trace-health-1"
        assert resp.json() == {
            "status": "ok",
            "database": "ok",
            "llm_base_url": "http://localhost:11434/v1",
            "llm_model": "qwen2.5:7b",
        }

    monkeypatch.setattr("app.main.check_database_health", AsyncMock(return_value=False))
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "degraded"
        assert resp.json()["database"] == "unreachable"


def test_chat_endpoint_success_and_provider_failure() -> None:
    settings = Settings(_env_file=None)
    stub_llm = SimpleNamespace(
        complete=AsyncMock(
            return_value=LLMCompletionResult(
                model="qwen2.5:7b",
                content="pong",
                latency_ms=12.3,
                usage=TokenUsage(prompt_tokens=4, completion_tokens=1, total_tokens=5),
            )
        ),
        close=AsyncMock(),
    )
    app = create_app(settings=settings, llm_client=stub_llm)  # type: ignore[arg-type]

    with TestClient(app) as client:
        resp = client.post(
            "/chat",
            json={"prompt": "ping"},
            headers={"X-Request-ID": "trace-chat-1"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["request_id"] == "trace-chat-1"
        assert body["content"] == "pong"
        assert body["usage"]["total_tokens"] == 5

    stub_llm.complete = AsyncMock(
        side_effect=APIConnectionError(request=SimpleNamespace())  # type: ignore[arg-type]
    )
    with TestClient(app) as client:
        resp = client.post("/chat", json={"prompt": "ping"})
        assert resp.status_code == 502
        assert resp.json()["detail"] == "LLM provider request failed"
