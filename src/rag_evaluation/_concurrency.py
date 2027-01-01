"""Structured concurrency helpers for ``Evaluator.aevaluate``."""

from __future__ import annotations

import asyncio
from collections.abc import Coroutine, Iterable
from typing import Any, TypeVar

T = TypeVar("T")


async def run_all(coroutines: Iterable[Coroutine[Any, Any, T]]) -> list[T]:
    """Run ``coroutines`` together and return their results in order.

    On the first failure the rest are cancelled and awaited, so no task outlives the
    call, and that first exception is raised as it is instead of an exception group.
    """
    failure: BaseException
    try:
        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(coroutine) for coroutine in coroutines]
    except BaseExceptionGroup as exc:
        failure = exc.exceptions[0]
    else:
        return [task.result() for task in tasks]
    raise failure
