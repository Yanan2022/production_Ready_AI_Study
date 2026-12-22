"""The only file that knows which company is behind the AI.

The rest of the app calls generate_answer, stream_answer, generate_json and
embed_texts. LLM_PROVIDER decides who answers.
"""

import asyncio
import logging
import os
import random
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Awaitable, Callable
from functools import lru_cache
from typing import Any

from dotenv import load_dotenv
from mistralai.client import Mistral
from openai import AsyncOpenAI

load_dotenv()  # real environment variables win over .env
logger = logging.getLogger("uvicorn.error")

Messages = list[dict[str, str]]
MAX_DELAY = 30.0  # never wait longer than this between two attempts


class LLMError(Exception):
    """A provider failure, with the HTTP status our API should return."""

    def __init__(self, message: str, status_code: int = 502):
        super().__init__(message)
        self.status_code = status_code


# --- Retry / backoff --------------------------------------------------------


def _retry_delay(exc: Exception, attempt: int) -> float:
    """Use the provider's Retry-After if given, else 1s, 2s, 4s... plus jitter."""
    headers = getattr(exc, "headers", None)  # Mistral
    if headers is None:  # OpenAI
        headers = getattr(getattr(exc, "response", None), "headers", None) or {}
    try:
        return min(max(float(headers["retry-after"]), 0), MAX_DELAY)
    except (KeyError, ValueError):
        base = float(os.getenv("LLM_RETRY_BASE_DELAY", "1.0"))
        return min(base * 2**attempt * random.uniform(1, 1.25), MAX_DELAY)


async def with_retry(call: Callable[[], Awaitable[Any]]) -> Any:
    """Run an async model call, waiting and retrying on 429 errors."""
    max_retries = int(os.getenv("LLM_MAX_RETRIES", "4"))
    attempt = 0
    while True:
        try:
            return await call()
        except Exception as exc:
            if getattr(exc, "status_code", None) != 429:
                logger.error("LLM call failed: %s", exc)
                raise LLMError("The AI provider returned an error.") from exc
            # OpenAI also uses 429 for "no credit left": waiting cannot fix that.
            if getattr(exc, "code", None) == "insufficient_quota":
                raise LLMError("The AI provider account has no quota left.", 503) from exc
            if attempt >= max_retries:
                raise LLMError("The AI provider is rate limiting us. Try again later.", 429) from exc
            delay = _retry_delay(exc, attempt)
            attempt += 1
            logger.warning("429 rate limit: retry %d/%d in %.2fs", attempt, max_retries, delay)
            await asyncio.sleep(delay)  # non-blocking: other users are still served


# --- Providers --------------------------------------------------------------


class Provider(ABC):
    """What every provider must be able to do."""

    model: str
    embed_model: str

    @abstractmethod
    async def complete(self, messages: Messages, json_mode: bool) -> str: ...

    @abstractmethod
    async def open_stream(self, messages: Messages) -> Any: ...

    @abstractmethod
    def delta(self, chunk: Any) -> str: ...

    @abstractmethod
    async def embed(self, texts: list[str]) -> list[list[float]]: ...


def _text(content: Any) -> str:
    """Mistral content is a string, or a list of parts for some models."""
    if isinstance(content, list):
        return "".join(getattr(part, "text", "") for part in content)
    return content or ""


class MistralProvider(Provider):
    def __init__(self) -> None:
        self.model = os.getenv("MISTRAL_MODEL", "mistral-small-latest")
        self.embed_model = os.getenv("MISTRAL_EMBED_MODEL", "mistral-embed-2312")
        self.client = Mistral(
            api_key=_require("MISTRAL_API_KEY"),
            server_url=os.getenv("MISTRAL_BASE_URL"),
        )

    async def complete(self, messages: Messages, json_mode: bool) -> str:
        extra = {"response_format": {"type": "json_object"}} if json_mode else {}
        r = await self.client.chat.complete_async(model=self.model, messages=messages, **extra)
        return _text(r.choices[0].message.content)

    async def open_stream(self, messages: Messages) -> Any:
        return await self.client.chat.stream_async(model=self.model, messages=messages)

    def delta(self, chunk: Any) -> str:
        return _text(chunk.data.choices[0].delta.content) if chunk.data.choices else ""

    async def embed(self, texts: list[str]) -> list[list[float]]:
        r = await self.client.embeddings.create_async(model=self.embed_model, inputs=texts)
        return [item.embedding for item in r.data]


class OpenAIProvider(Provider):
    def __init__(self) -> None:
        self.model = os.getenv("OPENAI_MODEL", "gpt-6-luna")
        self.embed_model = os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")
        # max_retries=0: with_retry is the single place that retries.
        # OPENAI_BASE_URL is read by the SDK itself.
        self.client = AsyncOpenAI(api_key=_require("OPENAI_API_KEY"), max_retries=0)

    async def complete(self, messages: Messages, json_mode: bool) -> str:
        extra = {"response_format": {"type": "json_object"}} if json_mode else {}
        r = await self.client.chat.completions.create(model=self.model, messages=messages, **extra)
        return r.choices[0].message.content or ""

    async def open_stream(self, messages: Messages) -> Any:
        return await self.client.chat.completions.create(
            model=self.model, messages=messages, stream=True
        )

    def delta(self, chunk: Any) -> str:
        return (chunk.choices[0].delta.content or "") if chunk.choices else ""

    async def embed(self, texts: list[str]) -> list[list[float]]:
        r = await self.client.embeddings.create(
            model=self.embed_model, input=texts, encoding_format="float"
        )
        return [item.embedding for item in r.data]


PROVIDERS: dict[str, type[Provider]] = {"mistral": MistralProvider, "openai": OpenAIProvider}


def _require(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise LLMError(f"{name} is not set. Add it to your .env file.", 503)
    return value


def provider_name() -> str:
    return os.getenv("LLM_PROVIDER", "mistral").strip().lower()


@lru_cache(maxsize=1)  # one client for the whole app, so connections are reused
def get_provider() -> Provider:
    name = provider_name()
    if name not in PROVIDERS:
        raise LLMError(f"Unknown LLM_PROVIDER '{name}'. Use one of: {', '.join(PROVIDERS)}.", 503)
    return PROVIDERS[name]()


# --- What the rest of the app uses ------------------------------------------


async def generate_answer(messages: Messages) -> str:
    provider = get_provider()
    return await with_retry(lambda: provider.complete(messages, json_mode=False))


async def generate_json(messages: Messages) -> str:
    """Return raw JSON text. The caller must still validate its shape."""
    provider = get_provider()
    return await with_retry(lambda: provider.complete(messages, json_mode=True))


async def stream_answer(messages: Messages) -> AsyncIterator[str]:
    """Yield the answer piece by piece.

    Only opening the stream is retried: once text has been sent to the user,
    starting again would repeat it.
    """
    provider = get_provider()
    stream = await with_retry(lambda: provider.open_stream(messages))
    async with stream:
        async for chunk in stream:
            if piece := provider.delta(chunk):
                yield piece


async def embed_texts(texts: list[str]) -> list[list[float]]:
    provider = get_provider()
    vectors: list[list[float]] = []
    for i in range(0, len(texts), 32):  # small batches, one at a time
        batch = texts[i : i + 32]
        vectors += await with_retry(lambda: provider.embed(batch))
    return vectors
