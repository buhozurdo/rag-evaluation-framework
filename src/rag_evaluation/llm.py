"""Provider-agnostic sync/async LLM judge protocols and built-in adapters."""

from __future__ import annotations

import importlib
import threading
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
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


@dataclass(frozen=True)
class JudgeUsage:
    """Tokens a judge has used since it was created.

    A judge that exposes a ``usage`` property of this type gets its tokens counted in the
    report metadata. Share a judge between simultaneous runs and their counts mix.
    """

    input_tokens: int = 0
    output_tokens: int = 0


class _UsageMeter:
    """Thread-safe running total of the tokens reported by a provider."""

    def __init__(self, input_field: str, output_field: str) -> None:
        self._fields = (input_field, output_field)
        self._lock = threading.Lock()
        self.total = JudgeUsage()

    def add(self, response: Any) -> None:
        usage = getattr(response, "usage", None)
        used = [getattr(usage, field, None) or 0 for field in self._fields]
        with self._lock:
            self.total = JudgeUsage(
                self.total.input_tokens + used[0], self.total.output_tokens + used[1]
            )


def _client_options(
    client: Any, async_client: Any, timeout: float | None, max_retries: int | None
) -> dict[str, Any]:
    """Options for the SDK clients the adapter creates; only the ones that were set."""
    options = {"timeout": timeout, "max_retries": max_retries}
    options = {name: value for name, value in options.items() if value is not None}
    if options and (client is not None or async_client is not None):
        raise ValueError(
            f"Set {' and '.join(options)} on your own client, not on the judge that receives it."
        )
    return options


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
    """Sync and async LLM judge backed by the optional ``openai`` SDK.

    Pass ``temperature=None`` for models that reject the parameter. ``timeout`` (seconds)
    and ``max_retries`` configure the SDK client; the SDK's own defaults apply otherwise.
    """

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        *,
        client: Any | None = None,
        async_client: Any | None = None,
        temperature: float | None = 0.0,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self._client = client
        self._async_client = async_client
        self._client_options = _client_options(client, async_client, timeout, max_retries)
        self._meter = _UsageMeter("prompt_tokens", "completion_tokens")
        if client is None and async_client is None:
            openai_mod = _import_sdk("openai", "openai", "OpenAIJudge")
            self._client = openai_mod.OpenAI(**self._client_options)

    @property
    def usage(self) -> JudgeUsage:
        """Tokens used by this judge so far."""
        return self._meter.total

    def _get_async_client(self) -> Any:
        if self._async_client is None:
            openai_mod = _import_sdk("openai", "openai", "OpenAIJudge")
            self._async_client = openai_mod.AsyncOpenAI(**self._client_options)
        return self._async_client

    def _request(self, prompt: str) -> dict[str, Any]:
        request: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
        }
        if self.temperature is not None:
            request["temperature"] = self.temperature
        return request

    def complete(self, prompt: str) -> str:
        """Send prompt to OpenAI Chat Completions and return response text."""
        if self._client is None:
            openai_mod = _import_sdk("openai", "openai", "OpenAIJudge")
            self._client = openai_mod.OpenAI(**self._client_options)
        response = self._client.chat.completions.create(**self._request(prompt))
        self._meter.add(response)
        return _extract_openai_text(response)

    async def acomplete(self, prompt: str) -> str:
        """Send prompt asynchronously via ``AsyncOpenAI`` and return response text."""
        response = await self._get_async_client().chat.completions.create(**self._request(prompt))
        self._meter.add(response)
        return _extract_openai_text(response)


DEFAULT_ANTHROPIC_MODEL = "claude-haiku-5-5"


class AnthropicJudge:
    """Sync and async LLM judge backed by the optional ``anthropic`` SDK.

    ``temperature`` is only sent when set explicitly, because current Claude models
    reject non-default sampling parameters. The default ``max_tokens`` leaves room for
    the model's built-in reasoning before it writes the JSON verdict. ``timeout``
    (seconds) and ``max_retries`` configure the SDK client; the SDK's own defaults apply
    otherwise.
    """

    def __init__(
        self,
        model: str = DEFAULT_ANTHROPIC_MODEL,
        *,
        client: Any | None = None,
        async_client: Any | None = None,
        max_tokens: int = 4096,
        temperature: float | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> None:
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self._client = client
        self._async_client = async_client
        self._client_options = _client_options(client, async_client, timeout, max_retries)
        self._meter = _UsageMeter("input_tokens", "output_tokens")
        if client is None and async_client is None:
            anthropic_mod = _import_sdk("anthropic", "anthropic", "AnthropicJudge")
            self._client = anthropic_mod.Anthropic(**self._client_options)

    @property
    def usage(self) -> JudgeUsage:
        """Tokens used by this judge so far."""
        return self._meter.total

    def _get_async_client(self) -> Any:
        if self._async_client is None:
            anthropic_mod = _import_sdk("anthropic", "anthropic", "AnthropicJudge")
            self._async_client = anthropic_mod.AsyncAnthropic(**self._client_options)
        return self._async_client

    def _request(self, prompt: str) -> dict[str, Any]:
        request: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if self.temperature is not None:
            request["temperature"] = self.temperature
        return request

    def complete(self, prompt: str) -> str:
        """Send prompt to Anthropic Messages API and return concatenated text."""
        if self._client is None:
            anthropic_mod = _import_sdk("anthropic", "anthropic", "AnthropicJudge")
            self._client = anthropic_mod.Anthropic(**self._client_options)
        response = self._client.messages.create(**self._request(prompt))
        self._meter.add(response)
        return _extract_anthropic_text(response)

    async def acomplete(self, prompt: str) -> str:
        """Send prompt asynchronously via ``AsyncAnthropic`` and return concatenated text."""
        response = await self._get_async_client().messages.create(**self._request(prompt))
        self._meter.add(response)
        return _extract_anthropic_text(response)
