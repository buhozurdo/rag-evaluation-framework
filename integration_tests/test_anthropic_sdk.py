"""``AnthropicJudge`` against the real ``anthropic`` package and a local stand-in for its API."""

from __future__ import annotations

import asyncio

from rag_evaluation import AnthropicJudge, JudgeUsage


def test_judge_with_the_real_sdk(fake_api, monkeypatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", fake_api.url)
    fake_api.reply = {
        "id": "1",
        "type": "message",
        "role": "assistant",
        "model": "some-model",
        "content": [{"type": "text", "text": "verdict"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 11, "output_tokens": 3},
    }
    judge = AnthropicJudge("some-model", timeout=12.0, max_retries=4)

    assert judge.complete("prompt") == "verdict"
    assert asyncio.run(judge.acomplete("prompt")) == "verdict"

    assert judge.usage == JudgeUsage(22, 6)
    assert [path for path, _body in fake_api.requests] == ["/v1/messages"] * 2
    for _path, body in fake_api.requests:
        assert body["model"] == "some-model"
        assert body["messages"] == [{"role": "user", "content": "prompt"}]
    for client in (judge._client, judge._async_client):
        assert (client.timeout, client.max_retries) == (12.0, 4)
