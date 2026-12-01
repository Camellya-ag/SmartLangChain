"""Composable synchronous and asynchronous execution primitives."""
from abc import ABC, abstractmethod
import asyncio
from collections.abc import Callable, Iterator, Mapping
import inspect
from typing import Any


class Runnable(ABC):
    @abstractmethod
    def invoke(self, value: Any) -> Any:
        """Process one input and return its output."""

    def __or__(self, other: "Runnable | Callable") -> "Chain":
        return Chain([self, as_runnable(other)])

    def batch(self, values: list[Any]) -> list[Any]:
        return [self.invoke(value) for value in values]

    def stream(self, value: Any) -> Iterator[Any]:
        """Fallback for non-streaming components: return the complete result once."""
        yield self.invoke(value)

    def transform(self, chunks: Iterator[Any]) -> Iterator[Any]:
        """Buffer input by default; components can override for incremental transforms."""
        try:
            sentinel = object()
            first = next(chunks, sentinel)
            if first is sentinel:
                return
            remaining = list(chunks)
            if remaining:
                if not isinstance(first, str) or not all(isinstance(chunk, str) for chunk in remaining):
                    raise TypeError("Default stream transform can only combine multiple string chunks")
                first = "".join([first, *remaining])
            yield from self.stream(first)
        finally:
            close = getattr(chunks, "close", None)
            if close:
                close()

    async def ainvoke(self, value: Any) -> Any:
        """Run a synchronous implementation in a worker thread by default."""
        return await asyncio.to_thread(self.invoke, value)

    async def abatch(self, values: list[Any], *, max_concurrency: int = 5) -> list[Any]:
        """Invoke inputs concurrently, preserving input order in the results."""
        if isinstance(max_concurrency, bool) or not isinstance(max_concurrency, int) or max_concurrency <= 0:
            raise ValueError("max_concurrency must be a positive integer")
        semaphore = asyncio.Semaphore(max_concurrency)

        async def run(value: Any) -> Any:
            async with semaphore:
                return await self.ainvoke(value)

        return await _gather_strict([run(value) for value in values])


async def _gather_strict(coroutines: list) -> list[Any]:
    """Cancel and drain sibling tasks when a task fails or the caller cancels."""
    tasks = [asyncio.create_task(coroutine) for coroutine in coroutines]
    try:
        return list(await asyncio.gather(*tasks))
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


def as_runnable(value: Any) -> Runnable:
    if isinstance(value, Runnable):
        return value
    if callable(value):
        return RunnableLambda(value)
    raise TypeError("A chain step must be a Runnable or callable")


class RunnableLambda(Runnable):
    def __init__(self, function: Callable):
        if inspect.iscoroutinefunction(function):
            raise TypeError("Use AsyncRunnableLambda for async functions")
        self.function = function

    def invoke(self, value: Any) -> Any:
        return self.function(value)


class AsyncRunnableLambda(Runnable):
    """Wrap an async function; it must be invoked through the async interface."""

    def __init__(self, function: Callable):
        if not inspect.iscoroutinefunction(function):
            raise TypeError("AsyncRunnableLambda requires an async function")
        self.function = function

    def invoke(self, value: Any) -> Any:
        raise TypeError("AsyncRunnableLambda requires ainvoke or abatch")

    async def ainvoke(self, value: Any) -> Any:
        return await self.function(value)


class Chain(Runnable):
    def __init__(self, steps: list[Runnable]):
        if not steps:
            raise ValueError("A chain needs at least one step")
        self.steps = tuple(as_runnable(step) for step in steps)

    def __or__(self, other: Runnable | Callable) -> "Chain":
        return Chain([*self.steps, as_runnable(other)])

    def invoke(self, value: Any) -> Any:
        for step in self.steps:
            value = step.invoke(value)
        return value

    def stream(self, value: Any) -> Iterator[Any]:
        chunks = self.steps[0].stream(value)
        for step in self.steps[1:]:
            chunks = step.transform(chunks)
        yield from chunks

    async def ainvoke(self, value: Any) -> Any:
        for step in self.steps:
            value = await step.ainvoke(value)
        return value


class RunnableParallel(Runnable):
    """Run named branches on the same input; async calls run concurrently."""
    def __init__(self, branches: Mapping[str, Runnable | Callable]):
        self.branches = {name: as_runnable(step) for name, step in branches.items()}

    def invoke(self, value: Any) -> dict[str, Any]:
        return {name: step.invoke(value) for name, step in self.branches.items()}

    async def ainvoke(self, value: Any) -> dict[str, Any]:
        names = list(self.branches)
        results = await _gather_strict([self.branches[name].ainvoke(value) for name in names])
        return dict(zip(names, results))
