"""Explicit, bounded retries for runnable operations."""
import asyncio
from collections.abc import AsyncIterator, Iterator
import math
from numbers import Real
import random
import time
from typing import Any

from .core import Runnable, as_runnable
from .exceptions import APIHTTPError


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
                 max_delay: float = 30, respect_retry_after: bool = False, jitter: bool = False):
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
        if not isinstance(respect_retry_after, bool):
            raise TypeError("respect_retry_after must be a bool")
        if not isinstance(jitter, bool):
            raise TypeError("jitter must be a bool")
        self.retry_exceptions, self.max_attempts = retry_exceptions, max_attempts
        self.respect_retry_after = respect_retry_after
        self.jitter = jitter

    def _wait(self, error: Exception, delay: float) -> float | None:
        retry_after = None
        if self.respect_retry_after and isinstance(error, APIHTTPError) and error.retry_after is not None:
            if error.retry_after > self.max_delay:
                return None
            retry_after = error.retry_after
        wait = random.uniform(0, delay) if self.jitter and delay else delay
        return max(wait, retry_after) if retry_after is not None else wait

    def invoke(self, value: Any) -> Any:
        delay = self.initial_delay
        for attempt in range(self.max_attempts):
            try:
                return self.runnable.invoke(value)
            except self.retry_exceptions as exc:
                if attempt == self.max_attempts - 1:
                    raise
                wait = self._wait(exc, delay)
                if wait is None:
                    raise
                if wait:
                    time.sleep(wait)
                delay = min(delay * self.backoff, self.max_delay)
        raise AssertionError("unreachable")

    async def ainvoke(self, value: Any) -> Any:
        delay = self.initial_delay
        for attempt in range(self.max_attempts):
            try:
                return await self.runnable.ainvoke(value)
            except self.retry_exceptions as exc:
                if attempt == self.max_attempts - 1:
                    raise
                wait = self._wait(exc, delay)
                if wait is None:
                    raise
                if wait:
                    await asyncio.sleep(wait)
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
            except self.retry_exceptions as exc:
                if emitted or attempt == self.max_attempts - 1:
                    raise
                wait = self._wait(exc, delay)
                if wait is None:
                    raise
                if wait:
                    time.sleep(wait)
                delay = min(delay * self.backoff, self.max_delay)

    async def astream(self, value: Any) -> AsyncIterator[Any]:
        delay = self.initial_delay
        for attempt in range(self.max_attempts):
            emitted = False
            try:
                chunks = self.runnable.astream(value)
                try:
                    async for chunk in chunks:
                        emitted = True
                        yield chunk
                finally:
                    close = getattr(chunks, "aclose", None)
                    if close:
                        await close()
                return
            except self.retry_exceptions as exc:
                if emitted or attempt == self.max_attempts - 1:
                    raise
                wait = self._wait(exc, delay)
                if wait is None:
                    raise
                if wait:
                    await asyncio.sleep(wait)
                delay = min(delay * self.backoff, self.max_delay)
