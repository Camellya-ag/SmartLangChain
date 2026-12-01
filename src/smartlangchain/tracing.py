"""Opt-in lifecycle events without capturing prompts, results, or exception messages."""
import asyncio
from collections.abc import AsyncIterator, Callable, Iterator
from dataclasses import dataclass
import inspect
import time
from typing import Any, Literal
import uuid
import warnings

from .core import Runnable, as_runnable
from .agents import ToolCallingModel
from .tools import ToolRegistry


@dataclass(frozen=True)
class TraceEvent:
    run_id: str
    name: str
    operation: Literal["invoke", "ainvoke", "stream", "transform", "astream", "atransform"]
    phase: Literal["start", "end", "error", "cancelled"]
    elapsed_seconds: float | None = None
    error_type: str | None = None


class TracedRunnable(Runnable):
    """Emit lifecycle events for one explicitly wrapped runnable."""

    def __init__(self, runnable: Runnable, observer: Callable[[TraceEvent], None], *, name: str):
        self.runnable = as_runnable(runnable)
        if not callable(observer) or inspect.iscoroutinefunction(observer):
            raise TypeError("observer must be a synchronous callable")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("name must be a nonempty string")
        self.observer, self.name = observer, name

    def _emit(self, event: TraceEvent) -> None:
        try:
            result = self.observer(event)
            if inspect.isawaitable(result):
                if inspect.iscoroutine(result):
                    result.close()
                raise TypeError("observer must not return an awaitable")
        except Exception as exc:
            # Observer failures are isolated; messages could contain sensitive values.
            try:
                warnings.warn(f"Trace observer failed: {type(exc).__name__}", RuntimeWarning, stacklevel=2)
            except Exception:
                pass

    def _start(self, operation):
        run_id, started = uuid.uuid4().hex, time.perf_counter()
        self._emit(TraceEvent(run_id, self.name, operation, "start"))
        return run_id, started

    def _finish(self, run_id, started, operation, phase, error=None):
        self._emit(TraceEvent(run_id, self.name, operation, phase, time.perf_counter() - started,
                              type(error).__name__ if error is not None else None))

    def invoke(self, value: Any) -> Any:
        run_id, started = self._start("invoke")
        try:
            result = self.runnable.invoke(value)
        except BaseException as exc:
            self._finish(run_id, started, "invoke", "error", exc)
            raise
        self._finish(run_id, started, "invoke", "end")
        return result

    async def ainvoke(self, value: Any) -> Any:
        run_id, started = self._start("ainvoke")
        try:
            result = await self.runnable.ainvoke(value)
        except asyncio.CancelledError:
            self._finish(run_id, started, "ainvoke", "cancelled")
            raise
        except BaseException as exc:
            self._finish(run_id, started, "ainvoke", "error", exc)
            raise
        self._finish(run_id, started, "ainvoke", "end")
        return result

    def _trace_stream(self, operation: str, create_iterator: Callable[[], Iterator[Any]]) -> Iterator[Any]:
        run_id, started = self._start(operation)
        try:
            yield from create_iterator()
        except GeneratorExit:
            self._finish(run_id, started, operation, "cancelled")
            raise
        except BaseException as exc:
            self._finish(run_id, started, operation, "error", exc)
            raise
        self._finish(run_id, started, operation, "end")

    def stream(self, value: Any) -> Iterator[Any]:
        yield from self._trace_stream("stream", lambda: self.runnable.stream(value))

    def transform(self, chunks: Iterator[Any]) -> Iterator[Any]:
        yield from self._trace_stream("transform", lambda: self.runnable.transform(chunks))

    async def _atrace_stream(self, operation: str,
                             create_iterator: Callable[[], AsyncIterator[Any]]) -> AsyncIterator[Any]:
        run_id, started = self._start(operation)
        try:
            chunks = create_iterator()
            try:
                async for chunk in chunks:
                    yield chunk
            finally:
                close = getattr(chunks, "aclose", None)
                if close:
                    await close()
        except (GeneratorExit, asyncio.CancelledError):
            self._finish(run_id, started, operation, "cancelled")
            raise
        except BaseException as exc:
            self._finish(run_id, started, operation, "error", exc)
            raise
        self._finish(run_id, started, operation, "end")

    def astream(self, value: Any) -> AsyncIterator[Any]:
        return self._atrace_stream("astream", lambda: self.runnable.astream(value))

    def atransform(self, chunks: AsyncIterator[Any]) -> AsyncIterator[Any]:
        return self._atrace_stream("atransform", lambda: self.runnable.atransform(chunks))


class _ToolModelRunnable(Runnable):
    def __init__(self, model: ToolCallingModel):
        self.model = model

    def invoke(self, value):
        messages, tools = value
        return self.model.complete(messages, tools)

    async def ainvoke(self, value):
        messages, tools = value
        return await self.model.acomplete(messages, tools)


class TracedToolCallingModel(ToolCallingModel):
    """Trace each tool-calling model request without including its contents."""

    def __init__(self, model: ToolCallingModel, observer: Callable[[TraceEvent], None], *, name: str = "agent.model"):
        if not isinstance(model, ToolCallingModel):
            raise TypeError("model must be a ToolCallingModel")
        self._traced = TracedRunnable(_ToolModelRunnable(model), observer, name=name)

    def complete(self, messages, tools):
        return self._traced.invoke((messages, tools))

    async def acomplete(self, messages, tools):
        return await self._traced.ainvoke((messages, tools))


class TracedToolRegistry(ToolRegistry):
    """Trace dispatched tools while retaining the wrapped registry's behavior."""

    def __init__(self, registry: ToolRegistry, observer: Callable[[TraceEvent], None], *, name: str = "agent.tool"):
        if not isinstance(registry, ToolRegistry):
            raise TypeError("registry must be a ToolRegistry")
        # Validate the observer and name with the same rules as TracedRunnable.
        TracedRunnable(registry, observer, name=name)
        self.registry, self.observer, self.name = registry, observer, name

    def schemas(self):
        return self.registry.schemas()

    def prepare(self, value):
        return self.registry.prepare(value)

    def ensure_synchronous(self, calls):
        return self.registry.ensure_synchronous(calls)

    def invoke(self, value):
        prepared = self.prepare(value)
        return TracedRunnable(self.registry, self.observer, name=f"{self.name}.{prepared['name']}").invoke(prepared)

    async def ainvoke(self, value):
        prepared = self.prepare(value)
        return await TracedRunnable(self.registry, self.observer,
                                    name=f"{self.name}.{prepared['name']}").ainvoke(prepared)
