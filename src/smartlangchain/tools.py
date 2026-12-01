"""Explicit, typed function tools and dispatch without automatic model execution."""
import inspect
import asyncio
from functools import partial
import math
import re
from collections.abc import Callable, Mapping
from typing import Any, get_args, get_origin, get_type_hints

from .core import Runnable


_JSON_TYPES = {str: "string", int: "integer", float: "number", bool: "boolean"}


def _is_function_kind(function: Callable, predicate: Callable) -> bool:
    if predicate(function):
        return True
    while isinstance(function, partial):
        function = function.func
    return predicate(function) or predicate(getattr(function, "__call__", None))


def _annotation_target(function: Callable) -> Callable:
    while isinstance(function, partial):
        function = function.func
    return function if inspect.isfunction(function) or inspect.ismethod(function) else function.__call__


def _completed_result(value: Any) -> Any:
    if inspect.isawaitable(value) or inspect.isgenerator(value) or inspect.isasyncgen(value):
        if inspect.iscoroutine(value) or inspect.isgenerator(value):
            value.close()
        raise TypeError("Tool functions must return a completed result, not an awaitable or generator")
    return value


def _matches_type(value: Any, expected: type) -> bool:
    if get_origin(expected) is list:
        element_type = get_args(expected)[0]
        return type(value) is list and all(_matches_type(element, element_type) for element in value)
    if expected is float:
        return type(value) in (int, float) and (type(value) is int or math.isfinite(value))
    return type(value) is expected


class Tool(Runnable):
    """Wrap a synchronous function with explicitly typed JSON arguments."""

    def __init__(self, function: Callable, *, name: str | None = None, description: str | None = None):
        self._validate_function(function)
        self.name = name if name is not None else getattr(function, "__name__", "")
        if not isinstance(self.name, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", self.name):
            raise ValueError("Tool name must contain 1-64 ASCII letters, digits, underscores or hyphens")
        self.description = description if description is not None else (inspect.getdoc(function) or "")
        if not isinstance(self.description, str):
            raise TypeError("Tool description must be a string")
        self.function = function
        self.signature = inspect.signature(function)
        try:
            annotations = get_type_hints(_annotation_target(function))
        except (NameError, TypeError) as exc:
            raise ValueError("Tool annotations must resolve to supported types") from exc
        self._types: dict[str, type] = {}
        for parameter in self.signature.parameters.values():
            if parameter.kind not in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY):
                raise TypeError("Tool parameters must be named; positional-only and variadic parameters are unsupported")
            annotation = annotations.get(parameter.name)
            supported = any(annotation is candidate for candidate in _JSON_TYPES)
            array_args = get_args(annotation)
            supported_list = (get_origin(annotation) is list and len(array_args) == 1
                              and any(array_args[0] is candidate for candidate in _JSON_TYPES))
            if not supported and not supported_list:
                raise TypeError(f"Parameter {parameter.name!r} needs a supported primitive or list annotation")
            if parameter.default is not inspect.Parameter.empty and not _matches_type(parameter.default, annotation):
                raise TypeError(f"Default for {parameter.name!r} does not match its annotation")
            self._types[parameter.name] = annotation

    @staticmethod
    def _validate_function(function: Callable) -> None:
        if (not callable(function) or any(_is_function_kind(function, predicate) for predicate in
                                         (inspect.iscoroutinefunction, inspect.isgeneratorfunction,
                                          inspect.isasyncgenfunction))):
            raise TypeError("Tool requires a synchronous function")

    def to_schema(self) -> dict[str, Any]:
        """Return a fresh chat-completions-style function schema."""
        properties = {}
        for name, annotation in self._types.items():
            if get_origin(annotation) is list:
                properties[name] = {"type": "array", "items": {"type": _JSON_TYPES[get_args(annotation)[0]]}}
            else:
                properties[name] = {"type": _JSON_TYPES[annotation]}
        required = [name for name, parameter in self.signature.parameters.items()
                    if parameter.default is inspect.Parameter.empty]
        return {"type": "function", "function": {"name": self.name, "description": self.description,
                "parameters": {"type": "object", "properties": properties, "required": required,
                               "additionalProperties": False}}}

    def validate_arguments(self, value: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(value, Mapping):
            raise TypeError("Tool arguments must be a mapping")
        if not all(isinstance(key, str) for key in value):
            raise TypeError("Tool argument names must be strings")
        arguments = dict(value)
        bound = self.signature.bind(**arguments)
        bound.apply_defaults()
        for name, argument in bound.arguments.items():
            if not _matches_type(argument, self._types[name]):
                raise TypeError(f"Argument {name!r} does not match its annotation")
        return {name: list(argument) if type(argument) is list else argument
                for name, argument in bound.arguments.items()}

    def invoke(self, value: Mapping[str, Any]) -> Any:
        return _completed_result(self.function(**self.validate_arguments(value)))


class AsyncTool(Tool):
    """Wrap an async function; call it through the async interface."""

    @staticmethod
    def _validate_function(function: Callable) -> None:
        if not callable(function) or not _is_function_kind(function, inspect.iscoroutinefunction):
            raise TypeError("AsyncTool requires an async function")

    def invoke(self, value: Mapping[str, Any]) -> Any:
        raise TypeError("AsyncTool requires ainvoke")

    async def ainvoke(self, value: Mapping[str, Any]) -> Any:
        return _completed_result(await self.function(**self.validate_arguments(value)))


class ToolRegistry(Runnable):
    """Dispatch a named call only to tools explicitly registered by the caller."""

    def __init__(self, tools: list[Tool]):
        self._tools: dict[str, Tool] = {}
        for tool in tools:
            if not isinstance(tool, Tool):
                raise TypeError("A registry only accepts Tool objects")
            if tool.name in self._tools:
                raise ValueError(f"Duplicate tool name: {tool.name}")
            self._tools[tool.name] = tool

    def schemas(self) -> list[dict[str, Any]]:
        return [tool.to_schema() for tool in self._tools.values()]

    def prepare(self, value: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(value, Mapping):
            raise TypeError("Tool call must be a mapping")
        if set(value) != {"name", "arguments"}:
            raise ValueError("Tool call must contain exactly name and arguments")
        name = value["name"]
        if not isinstance(name, str):
            raise TypeError("Tool name must be a string")
        if name not in self._tools:
            raise ValueError(f"Unknown tool: {name}")
        return {"name": name, "arguments": self._tools[name].validate_arguments(value["arguments"])}

    def validate(self, value: Mapping[str, Any]) -> None:
        self.prepare(value)

    def invoke(self, value: Mapping[str, Any]) -> Any:
        prepared = self.prepare(value)
        return self._tools[prepared["name"]].invoke(prepared["arguments"])

    def ensure_synchronous(self, calls: list[Mapping[str, Any]]) -> None:
        """Reject a batch containing async-only tools before any execution."""
        for call in calls:
            prepared = self.prepare(call)
            if isinstance(self._tools[prepared["name"]], AsyncTool):
                raise TypeError("AsyncTool requires ainvoke")

    async def ainvoke(self, value: Mapping[str, Any]) -> Any:
        prepared = self.prepare(value)
        tool = self._tools[prepared["name"]]
        if isinstance(tool, AsyncTool):
            return await tool.ainvoke(prepared["arguments"])
        return await asyncio.to_thread(self.invoke, prepared)
