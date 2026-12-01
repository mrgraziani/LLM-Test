import logging
import time

from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionMessageParam
from pydantic import BaseModel

from app.config import Settings

logger = logging.getLogger(__name__)


class TokenUsage(BaseModel):
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


class LLMCompletionResult(BaseModel):
    model: str
    content: str
    latency_ms: float
    usage: TokenUsage


class LLMClient:
    """Provider-agnostic OpenAI-compatible client (native Ollama or cloud APIs)."""

    def __init__(self, settings: Settings, client: AsyncOpenAI | None = None) -> None:
        self._model = settings.llm_model
        self._base_url = settings.llm_base_url
        self._client = client or AsyncOpenAI(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            timeout=settings.llm_timeout_seconds,
        )

    @property
    def model(self) -> str:
        return self._model

    @property
    def base_url(self) -> str:
        return self._base_url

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
        response = await self._client.chat.completions.create(
            model=self._model,
            messages=messages,
            temperature=temperature,
        )
        latency_ms = round((time.perf_counter() - started) * 1000, 2)

        content = response.choices[0].message.content or ""
        usage = TokenUsage(
            prompt_tokens=response.usage.prompt_tokens if response.usage else None,
            completion_tokens=response.usage.completion_tokens if response.usage else None,
            total_tokens=response.usage.total_tokens if response.usage else None,
        )

        logger.info(
            "llm.completion",
            extra={
                "model": response.model or self._model,
                "base_url": self._base_url,
                "latency_ms": latency_ms,
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
                "total_tokens": usage.total_tokens,
            },
        )

        return LLMCompletionResult(
            model=response.model or self._model,
            content=content,
            latency_ms=latency_ms,
            usage=usage,
        )

    async def close(self) -> None:
        await self._client.close()
