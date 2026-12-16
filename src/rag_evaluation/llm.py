"""Provider-agnostic sync/async LLM judge protocols and built-in adapters."""

from __future__ import annotations

import importlib
from collections.abc import Awaitable, Callable
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class LLMJudge(Protocol):
    """Minimal contract any synchronous LLM provider adapter must implement."""

    def complete(self, prompt: str) -> str:
        """Return a text completion for the given evaluation prompt."""
        ...


@runtime_checkable
class AsyncLLMJudge(Protocol):
    """Minimal contract any asynchronous LLM provider adapter must implement."""

    async def acomplete(self, prompt: str) -> str:
        """Return a text completion asynchronously for the given evaluation prompt."""
        ...


def _import_sdk(module_name: str, extra: str, class_name: str) -> Any:
    try:
        return importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        raise ImportError(
            f"The '{module_name}' package is required for {class_name}. "
            f"Install it with: pip install 'rag-evaluation-framework[{extra}]'"
        ) from exc


def _extract_openai_text(response: Any) -> str:
    content = response.choices[0].message.content
    return str(content) if content is not None else ""


def _extract_anthropic_text(response: Any) -> str:
    parts = [
        str(block.text)
        for block in response.content
        if getattr(block, "type", None) == "text" and hasattr(block, "text")
    ]
    return "".join(parts)


class CallableJudge:
    """Adapter wrapping a sync or async callable ``(prompt) -> response``."""

    def __init__(self, fn: Callable[[str], str | Awaitable[str]]) -> None:
        self._fn = fn

    def complete(self, prompt: str) -> str:
        """Invoke the wrapped callable synchronously."""
        result = self._fn(prompt)
        if isinstance(result, str):
            return result
        close = getattr(result, "close", None)
        if callable(close):
            close()
        raise TypeError(
            "CallableJudge received an async callable; use acomplete() or aevaluate()."
        )

    async def acomplete(self, prompt: str) -> str:
        """Invoke the wrapped callable, awaiting the result if it is awaitable."""
        result = self._fn(prompt)
        if isinstance(result, str):
            return result
        return await result


class OpenAIJudge:
    """Sync and async LLM judge backed by the optional ``openai`` SDK."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        *,
        client: Any | None = None,
        async_client: Any | None = None,
        temperature: float = 0.0,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self._client = client
        self._async_client = async_client
        if client is None and async_client is None:
            openai_mod = _import_sdk("openai", "openai", "OpenAIJudge")
            self._client = openai_mod.OpenAI()

    def _get_async_client(self) -> Any:
        if self._async_client is None:
            openai_mod = _import_sdk("openai", "openai", "OpenAIJudge")
            self._async_client = openai_mod.AsyncOpenAI()
        return self._async_client

    def complete(self, prompt: str) -> str:
        """Send prompt to OpenAI Chat Completions and return response text."""
        if self._client is None:
            openai_mod = _import_sdk("openai", "openai", "OpenAIJudge")
            self._client = openai_mod.OpenAI()
        response = self._client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        return _extract_openai_text(response)

    async def acomplete(self, prompt: str) -> str:
        """Send prompt asynchronously via ``AsyncOpenAI`` and return response text."""
        response = await self._get_async_client().chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        return _extract_openai_text(response)


class AnthropicJudge:
    """Sync and async LLM judge backed by the optional ``anthropic`` SDK."""

    def __init__(
        self,
        model: str = "claude-3-5-haiku-latest",
        *,
        client: Any | None = None,
        async_client: Any | None = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> None:
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self._client = client
        self._async_client = async_client
        if client is None and async_client is None:
            anthropic_mod = _import_sdk("anthropic", "anthropic", "AnthropicJudge")
            self._client = anthropic_mod.Anthropic()

    def _get_async_client(self) -> Any:
        if self._async_client is None:
            anthropic_mod = _import_sdk("anthropic", "anthropic", "AnthropicJudge")
            self._async_client = anthropic_mod.AsyncAnthropic()
        return self._async_client

    def complete(self, prompt: str) -> str:
        """Send prompt to Anthropic Messages API and return concatenated text."""
        if self._client is None:
            anthropic_mod = _import_sdk("anthropic", "anthropic", "AnthropicJudge")
            self._client = anthropic_mod.Anthropic()
        response = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        return _extract_anthropic_text(response)

    async def acomplete(self, prompt: str) -> str:
        """Send prompt asynchronously via ``AsyncAnthropic`` and return concatenated text."""
        response = await self._get_async_client().messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        return _extract_anthropic_text(response)
