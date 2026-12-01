"""Synchronous, composable execution primitives."""
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from typing import Any


class Runnable(ABC):
    @abstractmethod
    def invoke(self, value: Any) -> Any:
        """Process one input and return its output."""

    def __or__(self, other: "Runnable | Callable") -> "Chain":
        return Chain([self, as_runnable(other)])

    def batch(self, values: list[Any]) -> list[Any]:
        return [self.invoke(value) for value in values]


def as_runnable(value: Any) -> Runnable:
    if isinstance(value, Runnable):
        return value
    if callable(value):
        return RunnableLambda(value)
    raise TypeError("A chain step must be a Runnable or callable")


class RunnableLambda(Runnable):
    def __init__(self, function: Callable):
        self.function = function

    def invoke(self, value: Any) -> Any:
        return self.function(value)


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


class RunnableParallel(Runnable):
    """Run named branches on the same input, sequentially in this implementation."""
    def __init__(self, branches: Mapping[str, Runnable | Callable]):
        self.branches = {name: as_runnable(step) for name, step in branches.items()}

    def invoke(self, value: Any) -> dict[str, Any]:
        return {name: step.invoke(value) for name, step in self.branches.items()}
