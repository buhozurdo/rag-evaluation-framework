"""Call counting, concurrency limits and retries around a judge during one run."""

from __future__ import annotations

import asyncio
import random
import threading
import time
from collections.abc import Awaitable, Callable
from typing import TypeVar

from rag_evaluation.llm import AsyncLLMJudge, LLMJudge

T = TypeVar("T")

_MAX_BACKOFF_SECONDS = 30.0


class CallCounter:
    """Thread-safe counter of judge calls."""

    def __init__(self) -> None:
        self.value = 0
        self._lock = threading.Lock()

    def add(self) -> None:
        with self._lock:
            self.value += 1


class CountingJudge:
    """Synchronous judge that counts its calls."""

    def __init__(self, judge: LLMJudge, calls: CallCounter) -> None:
        self._judge = judge
        self._calls = calls

    def complete(self, prompt: str) -> str:
        self._calls.add()
        return self._judge.complete(prompt)


class LimitedJudge:
    """Asynchronous judge that counts its calls and holds a slot of ``limit`` during each."""

    def __init__(self, judge: AsyncLLMJudge, calls: CallCounter, limit: asyncio.Semaphore) -> None:
        self._judge = judge
        self._calls = calls
        self._limit = limit

    async def acomplete(self, prompt: str) -> str:
        async with self._limit:
            self._calls.add()
            return await self._judge.acomplete(prompt)


def _backoff(attempt: int) -> float:
    """Wait about 1, 2, 4... seconds, with jitter so parallel calls do not retry together."""
    return min(2.0**attempt, _MAX_BACKOFF_SECONDS) * random.uniform(0.5, 1.0)


def retry(call: Callable[[], T], retries: int) -> T:
    """Return ``call()``, repeating it up to ``retries`` times if it raises."""
    for attempt in range(retries):
        try:
            return call()
        except Exception:
            time.sleep(_backoff(attempt))
    return call()


async def aretry(call: Callable[[], Awaitable[T]], retries: int) -> T:
    """Asynchronous version of :func:`retry`."""
    for attempt in range(retries):
        try:
            return await call()
        except Exception:
            await asyncio.sleep(_backoff(attempt))
    return await call()
