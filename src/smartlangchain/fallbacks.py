"""Ordered fallback execution for explicitly selected failures."""
from collections.abc import AsyncIterator, Callable, Iterator
from typing import Any

from .core import Runnable, as_runnable


class RunnableWithFallbacks(Runnable):
    """Try alternatives in order when a configured exception occurs."""

    def __init__(self, runnable: Runnable | Callable, fallbacks: list[Runnable | Callable], *,
                 exceptions: tuple[type[Exception], ...]):
        if not isinstance(fallbacks, list) or not fallbacks:
            raise ValueError("fallbacks must be a nonempty list")
        if (not isinstance(exceptions, tuple) or not exceptions
                or any(not isinstance(error, type) or not issubclass(error, Exception) for error in exceptions)):
            raise ValueError("exceptions must be a nonempty tuple of Exception types")
        self.runnables = (as_runnable(runnable), *(as_runnable(fallback) for fallback in fallbacks))
        self.exceptions = exceptions

    def invoke(self, value: Any) -> Any:
        for index, runnable in enumerate(self.runnables):
            try:
                return runnable.invoke(value)
            except self.exceptions:
                if index == len(self.runnables) - 1:
                    raise
        raise AssertionError("unreachable")

    async def ainvoke(self, value: Any) -> Any:
        for index, runnable in enumerate(self.runnables):
            try:
                return await runnable.ainvoke(value)
            except self.exceptions:
                if index == len(self.runnables) - 1:
                    raise
        raise AssertionError("unreachable")

    def stream(self, value: Any) -> Iterator[Any]:
        for index, runnable in enumerate(self.runnables):
            emitted = False
            try:
                chunks = iter(runnable.stream(value))
                try:
                    for chunk in chunks:
                        emitted = True
                        yield chunk
                finally:
                    close = getattr(chunks, "close", None)
                    if close:
                        close()
                return
            except self.exceptions:
                if emitted or index == len(self.runnables) - 1:
                    raise

    async def astream(self, value: Any) -> AsyncIterator[Any]:
        for index, runnable in enumerate(self.runnables):
            emitted = False
            try:
                chunks = runnable.astream(value)
                try:
                    async for chunk in chunks:
                        emitted = True
                        yield chunk
                finally:
                    close = getattr(chunks, "aclose", None)
                    if close:
                        await close()
                return
            except self.exceptions:
                if emitted or index == len(self.runnables) - 1:
                    raise
