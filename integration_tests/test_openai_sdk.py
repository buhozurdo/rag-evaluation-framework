"""``OpenAIJudge`` against the real ``openai`` package and a local stand-in for its API."""

from __future__ import annotations

import asyncio

from rag_evaluation import JudgeUsage, OpenAIJudge


def test_judge_with_the_real_sdk(fake_api, monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setenv("OPENAI_BASE_URL", fake_api.url)
    fake_api.reply = {
        "id": "1",
        "object": "chat.completion",
        "created": 0,
        "model": "some-model",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "verdict"},
            }
        ],
        "usage": {"prompt_tokens": 11, "completion_tokens": 3, "total_tokens": 14},
    }
    judge = OpenAIJudge("some-model", timeout=12.0, max_retries=4)

    assert judge.complete("prompt") == "verdict"
    assert asyncio.run(judge.acomplete("prompt")) == "verdict"

    assert judge.usage == JudgeUsage(22, 6)
    assert [path for path, _body in fake_api.requests] == ["/chat/completions"] * 2
    for _path, body in fake_api.requests:
        assert body["model"] == "some-model"
        assert body["messages"] == [{"role": "user", "content": "prompt"}]
    for client in (judge._client, judge._async_client):
        assert (client.timeout, client.max_retries) == (12.0, 4)
