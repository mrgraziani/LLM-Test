import logging
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, Response
from openai import OpenAIError
from pydantic import BaseModel, Field

from app.config import Settings, get_settings
from app.db import check_database_health
from app.llm import LLMClient, StructuredOutputError, TokenUsage
from app.logging import configure_logging, request_id_ctx
from app.schemas import TRIAGE_SYSTEM_PROMPT, OrderTriageResult

logger = logging.getLogger(__name__)


class HealthResponse(BaseModel):
    status: str
    database: str
    llm_base_url: str
    llm_model: str


class ChatRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=4000)
    system_prompt: str | None = Field(default=None, max_length=2000)


class ChatResponse(BaseModel):
    request_id: str
    model: str
    content: str
    latency_ms: float
    usage: TokenUsage


class TriageRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)


class TriageResponse(BaseModel):
    request_id: str
    model: str
    result: OrderTriageResult
    attempts: int
    latency_ms: float
    usage: TokenUsage


def create_app(
    settings: Settings | None = None,
    llm_client: LLMClient | None = None,
) -> FastAPI:
    app_settings = settings or get_settings()
    configure_logging(app_settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        owns_client = llm_client is None
        client = llm_client or LLMClient(app_settings)
        app.state.settings = app_settings
        app.state.llm_client = client
        try:
            yield
        finally:
            if owns_client:
                await client.close()

    app = FastAPI(
        title="LLM Tool-Calling Microservice",
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def request_logging_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        req_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        token = request_id_ctx.set(req_id)
        started = time.perf_counter()
        try:
            response = await call_next(request)
        finally:
            latency_ms = round((time.perf_counter() - started) * 1000, 2)
            status_code = response.status_code if "response" in locals() else 500
            logger.info(
                "http.request",
                extra={
                    "http_method": request.method,
                    "http_path": request.url.path,
                    "status_code": status_code,
                    "latency_ms": latency_ms,
                },
            )
            request_id_ctx.reset(token)

        response.headers["X-Request-ID"] = req_id
        return response

    @app.get("/health", response_model=HealthResponse)
    async def health(request: Request) -> HealthResponse:
        cfg: Settings = request.app.state.settings
        db_ok = await check_database_health(cfg.database_url)
        return HealthResponse(
            status="ok" if db_ok else "degraded",
            database="ok" if db_ok else "unreachable",
            llm_base_url=cfg.llm_base_url,
            llm_model=cfg.llm_model,
        )

    @app.post("/chat", response_model=ChatResponse)
    async def chat(payload: ChatRequest, request: Request) -> ChatResponse:
        client: LLMClient = request.app.state.llm_client
        req_id = request_id_ctx.get() or ""
        try:
            result = await client.complete(
                payload.prompt,
                system_prompt=payload.system_prompt,
                temperature=0.0,
            )
        except OpenAIError as exc:
            logger.error("llm.provider_error", extra={"error": str(exc)})
            raise HTTPException(
                status_code=502,
                detail="LLM provider request failed",
            ) from exc

        return ChatResponse(
            request_id=req_id,
            model=result.model,
            content=result.content,
            latency_ms=result.latency_ms,
            usage=result.usage,
        )

    @app.post("/triage", response_model=TriageResponse)
    async def triage(payload: TriageRequest, request: Request) -> TriageResponse:
        client: LLMClient = request.app.state.llm_client
        req_id = request_id_ctx.get() or ""
        try:
            structured = await client.complete_structured(
                payload.message,
                response_model=OrderTriageResult,
                system_prompt=TRIAGE_SYSTEM_PROMPT,
                temperature=0.0,
            )
        except StructuredOutputError as exc:
            raise HTTPException(
                status_code=422,
                detail="LLM failed to produce a valid structured output",
            ) from exc
        except OpenAIError as exc:
            logger.error("llm.provider_error", extra={"error": str(exc)})
            raise HTTPException(
                status_code=502,
                detail="LLM provider request failed",
            ) from exc

        return TriageResponse(
            request_id=req_id,
            model=structured.model,
            result=structured.parsed,
            attempts=structured.attempts,
            latency_ms=structured.latency_ms,
            usage=structured.usage,
        )

    return app


app = create_app()
