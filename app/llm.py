import asyncio
import json
import logging
import random
import time
from collections.abc import Awaitable, Callable
from typing import Generic, TypeVar

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    InternalServerError,
    OpenAIError,
    RateLimitError,
)
from openai.types.chat import ChatCompletion, ChatCompletionMessageParam
from pydantic import BaseModel, ValidationError

from app.config import Settings

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class TokenUsage(BaseModel):
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


class LLMCompletionResult(BaseModel):
    model: str
    content: str
    latency_ms: float
    usage: TokenUsage


class StructuredCompletionResult(BaseModel, Generic[T]):
    model: str
    parsed: T
    attempts: int
    latency_ms: float
    usage: TokenUsage


class StructuredOutputError(Exception):
    """Raised when the LLM fails schema validation after exhausting repair retries."""

    def __init__(
        self,
        message: str,
        *,
        attempts: int,
        last_error: str,
        raw_content: str,
    ) -> None:
        super().__init__(message)
        self.attempts = attempts
        self.last_error = last_error
        self.raw_content = raw_content


def _is_transient_error(exc: OpenAIError) -> bool:
    if isinstance(
        exc,
        (APIConnectionError, APITimeoutError, RateLimitError, InternalServerError),
    ):
        return True
    if isinstance(exc, APIStatusError):
        return exc.status_code in (408, 409, 429) or exc.status_code >= 500
    return False


def _add_optional_int(left: int | None, right: int | None) -> int | None:
    if left is None and right is None:
        return None
    return (left or 0) + (right or 0)


def _merge_usage(left: TokenUsage, right: TokenUsage) -> TokenUsage:
    return TokenUsage(
        prompt_tokens=_add_optional_int(left.prompt_tokens, right.prompt_tokens),
        completion_tokens=_add_optional_int(left.completion_tokens, right.completion_tokens),
        total_tokens=_add_optional_int(left.total_tokens, right.total_tokens),
    )


def _extract_usage(response: ChatCompletion) -> TokenUsage:
    if response.usage is None:
        return TokenUsage()
    return TokenUsage(
        prompt_tokens=response.usage.prompt_tokens,
        completion_tokens=response.usage.completion_tokens,
        total_tokens=response.usage.total_tokens,
    )


def _enforce_strict_object_schema(node: object) -> None:
    if not isinstance(node, dict):
        return

    if node.get("type") == "object" and isinstance(node.get("properties"), dict):
        node["additionalProperties"] = False
        node["required"] = list(node["properties"].keys())
        for prop_schema in node["properties"].values():
            _enforce_strict_object_schema(prop_schema)

    if isinstance(node.get("$defs"), dict):
        for def_schema in node["$defs"].values():
            _enforce_strict_object_schema(def_schema)

    if isinstance(node.get("items"), dict):
        _enforce_strict_object_schema(node["items"])

    for composite_key in ("anyOf", "oneOf", "allOf"):
        variants = node.get(composite_key)
        if isinstance(variants, list):
            for variant in variants:
                _enforce_strict_object_schema(variant)


def build_strict_json_schema(model_cls: type[BaseModel]) -> dict[str, object]:
    schema = model_cls.model_json_schema()
    _enforce_strict_object_schema(schema)
    return schema


class LLMClient:
    """Provider-agnostic OpenAI-compatible client (native Ollama or cloud APIs)."""

    def __init__(
        self,
        settings: Settings,
        client: AsyncOpenAI | None = None,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
        jitter_fn: Callable[[float, float], float] = random.uniform,
    ) -> None:
        self._model = settings.llm_model
        self._base_url = settings.llm_base_url
        self._max_transport_retries = settings.llm_max_transport_retries
        self._backoff_base_seconds = settings.llm_backoff_base_seconds
        self._max_repair_retries = settings.llm_max_repair_retries
        self._sleep = sleep_fn
        self._jitter = jitter_fn
        self._client = client or AsyncOpenAI(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            timeout=settings.llm_timeout_seconds,
            max_retries=0,
        )

    @property
    def model(self) -> str:
        return self._model

    @property
    def base_url(self) -> str:
        return self._base_url

    async def _create_completion_with_backoff(
        self,
        *,
        messages: list[ChatCompletionMessageParam],
        temperature: float,
        response_format: dict[str, object] | None = None,
    ) -> ChatCompletion:
        for attempt in range(self._max_transport_retries + 1):
            try:
                if response_format is not None:
                    return await self._client.chat.completions.create(
                        model=self._model,
                        messages=messages,
                        temperature=temperature,
                        response_format=response_format,  # type: ignore[arg-type]
                    )
                return await self._client.chat.completions.create(
                    model=self._model,
                    messages=messages,
                    temperature=temperature,
                )
            except OpenAIError as exc:
                if not _is_transient_error(exc) or attempt >= self._max_transport_retries:
                    raise

                base_delay = self._backoff_base_seconds * (2**attempt)
                delay = round(base_delay + self._jitter(0.0, base_delay * 0.25), 3)
                logger.warning(
                    "llm.transport_retry",
                    extra={
                        "model": self._model,
                        "attempt": attempt + 1,
                        "max_retries": self._max_transport_retries,
                        "delay_seconds": delay,
                        "error_type": type(exc).__name__,
                    },
                )
                await self._sleep(delay)

        raise RuntimeError("Unreachable transport retry loop state")

    async def complete(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.0,
    ) -> LLMCompletionResult:
        messages: list[ChatCompletionMessageParam] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        started = time.perf_counter()
        response = await self._create_completion_with_backoff(
            messages=messages,
            temperature=temperature,
        )
        latency_ms = round((time.perf_counter() - started) * 1000, 2)

        content = response.choices[0].message.content or ""
        usage = _extract_usage(response)
        resolved_model = response.model or self._model

        logger.info(
            "llm.completion",
            extra={
                "model": resolved_model,
                "base_url": self._base_url,
                "latency_ms": latency_ms,
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
                "total_tokens": usage.total_tokens,
            },
        )

        return LLMCompletionResult(
            model=resolved_model,
            content=content,
            latency_ms=latency_ms,
            usage=usage,
        )

    async def complete_structured(
        self,
        prompt: str,
        *,
        response_model: type[T],
        system_prompt: str | None = None,
        temperature: float = 0.0,
    ) -> StructuredCompletionResult[T]:
        schema = build_strict_json_schema(response_model)
        response_format: dict[str, object] = {
            "type": "json_schema",
            "json_schema": {
                "name": response_model.__name__,
                "strict": True,
                "schema": schema,
            },
        }

        messages: list[ChatCompletionMessageParam] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        started = time.perf_counter()
        total_usage = TokenUsage()
        resolved_model = self._model
        last_content = ""
        last_error = ""

        max_attempts = self._max_repair_retries + 1
        for attempt in range(1, max_attempts + 1):
            response = await self._create_completion_with_backoff(
                messages=messages,
                temperature=temperature,
                response_format=response_format,
            )
            resolved_model = response.model or self._model
            total_usage = _merge_usage(total_usage, _extract_usage(response))
            last_content = (response.choices[0].message.content or "").strip()

            try:
                parsed = response_model.model_validate_json(last_content)
                latency_ms = round((time.perf_counter() - started) * 1000, 2)
                logger.info(
                    "llm.structured_completion",
                    extra={
                        "model": resolved_model,
                        "base_url": self._base_url,
                        "schema": response_model.__name__,
                        "attempts": attempt,
                        "repaired": attempt > 1,
                        "latency_ms": latency_ms,
                        "prompt_tokens": total_usage.prompt_tokens,
                        "completion_tokens": total_usage.completion_tokens,
                        "total_tokens": total_usage.total_tokens,
                    },
                )
                return StructuredCompletionResult[T](
                    model=resolved_model,
                    parsed=parsed,
                    attempts=attempt,
                    latency_ms=latency_ms,
                    usage=total_usage,
                )
            except ValidationError as exc:
                error_details = exc.errors(include_url=False)
                last_error = json.dumps(error_details, default=str)
                logger.warning(
                    "llm.validation_repair",
                    extra={
                        "model": resolved_model,
                        "schema": response_model.__name__,
                        "attempt": attempt,
                        "max_attempts": max_attempts,
                        "error_count": len(error_details),
                        "errors": last_error,
                    },
                )
                if attempt >= max_attempts:
                    break

                messages.append({"role": "assistant", "content": last_content})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Your previous JSON output failed schema validation:\n"
                            f"{last_error}\n"
                            "Return ONLY a corrected JSON object matching the required schema. "
                            "If a nullable field failed because the input had an invalid value, "
                            "set it to null instead of fabricating a value."
                        ),
                    }
                )

        logger.error(
            "llm.structured_output_failed",
            extra={
                "model": resolved_model,
                "schema": response_model.__name__,
                "attempts": max_attempts,
                "last_error": last_error,
            },
        )
        raise StructuredOutputError(
            f"Failed to validate {response_model.__name__} after {max_attempts} attempts",
            attempts=max_attempts,
            last_error=last_error,
            raw_content=last_content,
        )

    async def close(self) -> None:
        await self._client.close()
