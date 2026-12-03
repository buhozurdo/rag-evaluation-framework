"""Provider-agnostic LLM judge protocol and built-in adapters."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class LLMJudge(Protocol):
    """Minimal contract any LLM provider adapter must implement."""

    def complete(self, prompt: str) -> str:
        """Return a text completion for the given evaluation prompt."""
        ...


class CallableJudge:
    """Adapter wrapping a plain Python callable ``(prompt) -> response``."""

    def __init__(self, fn: Callable[[str], str]) -> None:
        self._fn = fn

    def complete(self, prompt: str) -> str:
        """Invoke the wrapped callable with the prompt."""
        return self._fn(prompt)


class OpenAIJudge:
    """LLM judge backed by the optional ``openai`` SDK."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        *,
        client: Any | None = None,
        temperature: float = 0.0,
    ) -> None:
        self.model = model
        self.temperature = temperature
        if client is not None:
            self._client = client
        else:
            try:
                openai_mod: Any = importlib.import_module("openai")
            except ModuleNotFoundError as exc:
                raise ImportError(
                    "The 'openai' package is required for OpenAIJudge. "
                    "Install it with: pip install 'rag-evaluation-framework[openai]'"
                ) from exc
            self._client = openai_mod.OpenAI()

    def complete(self, prompt: str) -> str:
        """Send prompt to OpenAI Chat Completions and return response text."""
        response = self._client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        content = response.choices[0].message.content
        return str(content) if content is not None else ""


class AnthropicJudge:
    """LLM judge backed by the optional ``anthropic`` SDK."""

    def __init__(
        self,
        model: str = "claude-3-5-haiku-latest",
        *,
        client: Any | None = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> None:
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        if client is not None:
            self._client = client
        else:
            try:
                anthropic_mod: Any = importlib.import_module("anthropic")
            except ModuleNotFoundError as exc:
                raise ImportError(
                    "The 'anthropic' package is required for AnthropicJudge. "
                    "Install it with: pip install 'rag-evaluation-framework[anthropic]'"
                ) from exc
            self._client = anthropic_mod.Anthropic()

    def complete(self, prompt: str) -> str:
        """Send prompt to Anthropic Messages API and return concatenated text."""
        response = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        parts = [
            str(block.text)
            for block in response.content
            if getattr(block, "type", None) == "text" and hasattr(block, "text")
        ]
        return "".join(parts)
