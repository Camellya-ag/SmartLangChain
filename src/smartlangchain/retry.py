"""Explicit, bounded retries for runnable operations."""
import asyncio
from collections.abc import Iterator
import math
from numbers import Real
import time
from typing import Any

from .core import Runnable, as_runnable


def _finite_number(value: Real, name: str, minimum: float) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite number >= {minimum}")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be a finite number >= {minimum}") from exc
    if not math.isfinite(number) or number < minimum:
        raise ValueError(f"{name} must be a finite number >= {minimum}")
    return number


class RunnableWithRetry(Runnable):
    """Retry explicitly selected exceptions; streaming retries only before first output."""

    def __init__(self, runnable: Runnable, *, retry_exceptions: tuple[type[Exception], ...],
                 max_attempts: int = 3, initial_delay: float = 0, backoff: float = 2,
                 max_delay: float = 30):
        self.runnable = as_runnable(runnable)
        if (not isinstance(retry_exceptions, tuple) or not retry_exceptions
                or any(not isinstance(error, type) or not issubclass(error, Exception) for error in retry_exceptions)):
            raise ValueError("retry_exceptions must be a nonempty tuple of Exception types")
        if isinstance(max_attempts, bool) or not isinstance(max_attempts, int) or max_attempts <= 0:
            raise ValueError("max_attempts must be a positive integer")
        self.initial_delay = _finite_number(initial_delay, "initial_delay", 0)
        self.backoff = _finite_number(backoff, "backoff", 1)
        self.max_delay = _finite_number(max_delay, "max_delay", 0)
        if self.initial_delay > self.max_delay:
            raise ValueError("initial_delay must not exceed max_delay")
        self.retry_exceptions, self.max_attempts = retry_exceptions, max_attempts

    def invoke(self, value: Any) -> Any:
        delay = self.initial_delay
        for attempt in range(self.max_attempts):
            try:
                return self.runnable.invoke(value)
            except self.retry_exceptions:
                if attempt == self.max_attempts - 1:
                    raise
                if delay:
                    time.sleep(delay)
                delay = min(delay * self.backoff, self.max_delay)
        raise AssertionError("unreachable")

    async def ainvoke(self, value: Any) -> Any:
        delay = self.initial_delay
        for attempt in range(self.max_attempts):
            try:
                return await self.runnable.ainvoke(value)
            except self.retry_exceptions:
                if attempt == self.max_attempts - 1:
                    raise
                if delay:
                    await asyncio.sleep(delay)
                delay = min(delay * self.backoff, self.max_delay)
        raise AssertionError("unreachable")

    def stream(self, value: Any) -> Iterator[Any]:
        delay = self.initial_delay
        for attempt in range(self.max_attempts):
            emitted = False
            try:
                chunks = iter(self.runnable.stream(value))
                try:
                    for chunk in chunks:
                        emitted = True
                        yield chunk
                finally:
                    close = getattr(chunks, "close", None)
                    if close:
                        close()
                return
            except self.retry_exceptions:
                if emitted or attempt == self.max_attempts - 1:
                    raise
                if delay:
                    time.sleep(delay)
                delay = min(delay * self.backoff, self.max_delay)
