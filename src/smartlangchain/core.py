"""Composable synchronous and asynchronous execution primitives."""
from abc import ABC, abstractmethod
import asyncio
from collections.abc import AsyncIterator, Callable, Iterator, Mapping
import inspect
from functools import partial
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

    async def astream(self, value: Any) -> AsyncIterator[Any]:
        """Yield one complete async result unless a component implements streaming."""
        yield await self.ainvoke(value)

    async def atransform(self, chunks: AsyncIterator[Any]) -> AsyncIterator[Any]:
        """Buffer upstream chunks before calling the component's async stream."""
        try:
            items = [chunk async for chunk in chunks]
            if not items:
                return
            if len(items) > 1:
                if not all(isinstance(chunk, str) for chunk in items):
                    raise TypeError("Default async stream transform can only combine multiple string chunks")
                value = "".join(items)
            else:
                value = items[0]
            stream = self.astream(value)
            try:
                async for chunk in stream:
                    yield chunk
            finally:
                close = getattr(stream, "aclose", None)
                if close:
                    await close()
        finally:
            close = getattr(chunks, "aclose", None)
            if close:
                await close()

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


def _is_async_callable(function: Callable) -> bool:
    if inspect.iscoroutinefunction(function):
        return True
    while isinstance(function, partial):
        function = function.func
    return inspect.iscoroutinefunction(function) or inspect.iscoroutinefunction(getattr(function, "__call__", None))


def _completed_result(value: Any) -> Any:
    if inspect.isawaitable(value):
        if inspect.iscoroutine(value):
            value.close()
        raise TypeError("Runnable function returned an awaitable instead of a completed result")
    return value


class RunnableLambda(Runnable):
    def __init__(self, function: Callable):
        if not callable(function):
            raise TypeError("RunnableLambda requires a callable")
        if _is_async_callable(function):
            raise TypeError("Use AsyncRunnableLambda for async functions")
        self.function = function

    def invoke(self, value: Any) -> Any:
        return _completed_result(self.function(value))


class AsyncRunnableLambda(Runnable):
    """Wrap an async function; it must be invoked through the async interface."""

    def __init__(self, function: Callable):
        if not callable(function) or not _is_async_callable(function):
            raise TypeError("AsyncRunnableLambda requires an async function")
        self.function = function

    def invoke(self, value: Any) -> Any:
        raise TypeError("AsyncRunnableLambda requires ainvoke or abatch")

    async def ainvoke(self, value: Any) -> Any:
        return _completed_result(await self.function(value))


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

    async def astream(self, value: Any) -> AsyncIterator[Any]:
        chunks = self.steps[0].astream(value)
        for step in self.steps[1:]:
            chunks = step.atransform(chunks)
        try:
            async for chunk in chunks:
                yield chunk
        finally:
            close = getattr(chunks, "aclose", None)
            if close:
                await close()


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


class RunnablePassthrough(Runnable):
    """Return the input unchanged; pass streaming chunks through individually."""

    def invoke(self, value: Any) -> Any:
        return value

    async def ainvoke(self, value: Any) -> Any:
        return value

    def transform(self, chunks: Iterator[Any]) -> Iterator[Any]:
        try:
            for chunk in chunks:
                yield chunk
        finally:
            close = getattr(chunks, "close", None)
            if close:
                close()

    async def atransform(self, chunks: AsyncIterator[Any]) -> AsyncIterator[Any]:
        try:
            async for chunk in chunks:
                yield chunk
        finally:
            close = getattr(chunks, "aclose", None)
            if close:
                await close()


class RunnableBranch(Runnable):
    """Choose the first matching condition or a required default runnable."""

    def __init__(self, branches: list[tuple[Runnable | Callable, Runnable | Callable]], *,
                 default: Runnable | Callable):
        if not isinstance(branches, list) or not branches:
            raise ValueError("branches must be a nonempty list of condition/runnable pairs")
        prepared = []
        for branch in branches:
            if not isinstance(branch, tuple) or len(branch) != 2:
                raise TypeError("each branch must be a (condition, runnable) tuple")
            prepared.append((as_runnable(branch[0]), as_runnable(branch[1])))
        self.branches, self.default = tuple(prepared), as_runnable(default)

    @staticmethod
    def _condition(value: Any) -> bool:
        if type(value) is not bool:
            raise TypeError("branch conditions must return a bool")
        return value

    def _select(self, value: Any) -> Runnable:
        for condition, branch in self.branches:
            if self._condition(condition.invoke(value)):
                return branch
        return self.default

    def invoke(self, value: Any) -> Any:
        return self._select(value).invoke(value)

    def stream(self, value: Any) -> Iterator[Any]:
        yield from self._select(value).stream(value)

    async def _aselect(self, value: Any) -> Runnable:
        for condition, branch in self.branches:
            if self._condition(await condition.ainvoke(value)):
                return branch
        return self.default

    async def ainvoke(self, value: Any) -> Any:
        return await (await self._aselect(value)).ainvoke(value)

    async def astream(self, value: Any) -> AsyncIterator[Any]:
        branch = await self._aselect(value)
        chunks = branch.astream(value)
        try:
            async for chunk in chunks:
                yield chunk
        finally:
            close = getattr(chunks, "aclose", None)
            if close:
                await close()


class RunnableAssign(Runnable):
    """Add computed fields to a mapping without overwriting existing keys."""

    def __init__(self, fields: Mapping[str, Runnable | Callable]):
        if not isinstance(fields, Mapping) or not fields:
            raise ValueError("fields must be a nonempty mapping")
        if any(not isinstance(name, str) or not name for name in fields):
            raise ValueError("field names must be nonempty strings")
        self.parallel = RunnableParallel(fields)

    def _input(self, value: Any) -> dict:
        if not isinstance(value, Mapping):
            raise TypeError("RunnableAssign expects a mapping")
        original = dict(value)
        if set(original) & set(self.parallel.branches):
            raise ValueError("assigned fields must not overwrite existing keys")
        return original

    def invoke(self, value: Any) -> dict:
        original = self._input(value)
        additions = self.parallel.invoke(original)
        return {**original, **additions}

    async def ainvoke(self, value: Any) -> dict:
        original = self._input(value)
        additions = await self.parallel.ainvoke(original)
        return {**original, **additions}
