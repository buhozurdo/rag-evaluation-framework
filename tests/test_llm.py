"""Tests for LLM judge protocols, SDK loading and adapter edge cases."""

from __future__ import annotations

import asyncio
import importlib
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from rag_evaluation.llm import (
    AnthropicJudge,
    AsyncLLMJudge,
    CallableJudge,
    LLMJudge,
    OpenAIJudge,
)


def _openai_response(text: str | None) -> SimpleNamespace:
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


def _anthropic_response(text: str) -> SimpleNamespace:
    return SimpleNamespace(
        content=[
            SimpleNamespace(type="tool_use"),
            SimpleNamespace(type="text", text=text),
        ]
    )


def _fake_openai_module() -> ModuleType:
    module = ModuleType("openai")

    class OpenAI:
        def __init__(self, **options: Any) -> None:
            self.options = options
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(create=lambda **_kw: _openai_response("sync-oa"))
            )

    class AsyncOpenAI:
        def __init__(self, **options: Any) -> None:
            self.options = options
            async def create(**_kw: Any) -> SimpleNamespace:
                return _openai_response(None)

            self.chat = SimpleNamespace(completions=SimpleNamespace(create=create))

    module.OpenAI = OpenAI  # type: ignore[attr-defined]
    module.AsyncOpenAI = AsyncOpenAI  # type: ignore[attr-defined]
    return module


def _fake_anthropic_module() -> ModuleType:
    module = ModuleType("anthropic")

    class Anthropic:
        def __init__(self, **options: Any) -> None:
            self.options = options
            self.messages = SimpleNamespace(create=lambda **_kw: _anthropic_response("sync-an"))

    class AsyncAnthropic:
        def __init__(self, **options: Any) -> None:
            self.options = options
            async def create(**_kw: Any) -> SimpleNamespace:
                return _anthropic_response("async-an")

            self.messages = SimpleNamespace(create=create)

    module.Anthropic = Anthropic  # type: ignore[attr-defined]
    module.AsyncAnthropic = AsyncAnthropic  # type: ignore[attr-defined]
    return module


def test_protocol_stubs_return_none_and_runtime_checks() -> None:
    dummy = SimpleNamespace()
    assert LLMJudge.complete(dummy, "p") is None  # type: ignore[arg-type,func-returns-value]
    assert asyncio.run(AsyncLLMJudge.acomplete(dummy, "p")) is None  # type: ignore[arg-type]
    assert isinstance(CallableJudge(lambda p: p), LLMJudge)
    assert not isinstance(dummy, AsyncLLMJudge)


def test_callable_judge_rejects_non_string_without_close_and_accepts_sync_in_async() -> None:
    judge = CallableJudge(lambda _p: object())  # type: ignore[arg-type,return-value]
    with pytest.raises(TypeError, match="async callable"):
        judge.complete("p")

    sync_judge = CallableJudge(lambda p: f"echo:{p}")
    assert asyncio.run(sync_judge.acomplete("hi")) == "echo:hi"


def test_missing_sdk_raises_helpful_import_error(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = importlib.import_module

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name in {"openai", "anthropic"}:
            raise ModuleNotFoundError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", fake_import)
    with pytest.raises(ImportError, match=r"rag-evaluation-framework\[openai\]"):
        OpenAIJudge()
    with pytest.raises(ImportError, match=r"rag-evaluation-framework\[anthropic\]"):
        AnthropicJudge()


def test_openai_judge_lazily_creates_sdk_clients(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "openai", _fake_openai_module())

    default = OpenAIJudge()
    assert default.complete("p") == "sync-oa"
    assert asyncio.run(default.acomplete("p")) == ""

    async_only = OpenAIJudge(async_client=SimpleNamespace())
    assert async_only.complete("p") == "sync-oa"


def test_anthropic_judge_lazily_creates_sdk_clients(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "anthropic", _fake_anthropic_module())

    default = AnthropicJudge()
    assert default.complete("p") == "sync-an"
    assert asyncio.run(default.acomplete("p")) == "async-an"

    async_only = AnthropicJudge(async_client=SimpleNamespace())
    assert async_only.complete("p") == "sync-an"


@pytest.mark.parametrize(
    ("judge_class", "module"),
    [
        (OpenAIJudge, ("openai", _fake_openai_module())),
        (AnthropicJudge, ("anthropic", _fake_anthropic_module())),
    ],
)
def test_judges_configure_the_sdk_clients(
    judge_class: Any, module: tuple[str, ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, *module)
    judge = judge_class(timeout=30.0, max_retries=5)
    assert judge._client.options == {"timeout": 30.0, "max_retries": 5}
    assert judge._get_async_client().options == {"timeout": 30.0, "max_retries": 5}
    assert judge_class()._client.options == {}


def test_anthropic_judge_defaults_to_current_model_without_sampling_params() -> None:
    calls: list[dict[str, Any]] = []

    def create(**kwargs: Any) -> SimpleNamespace:
        calls.append(kwargs)
        return _anthropic_response("ok")

    judge = AnthropicJudge(client=SimpleNamespace(messages=SimpleNamespace(create=create)))
    assert judge.complete("p") == "ok"
    assert calls[-1]["model"] == "claude-haiku-5-5"
    assert calls[-1]["max_tokens"] == 4096
    assert "temperature" not in calls[-1]

    tuned = AnthropicJudge(
        "claude-sonnet-5-5",
        client=SimpleNamespace(messages=SimpleNamespace(create=create)),
        temperature=0.0,
    )
    tuned.complete("p")
    assert calls[-1]["model"] == "claude-sonnet-5-5"
    assert calls[-1]["temperature"] == 0.0
