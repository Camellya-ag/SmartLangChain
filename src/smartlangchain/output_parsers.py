"""Parsers for text returned by models."""
import json
import math
from collections.abc import AsyncIterator, Iterator, Mapping
from typing import Any, get_args, get_origin
from .core import Runnable


class StringOutputParser(Runnable):
    def invoke(self, value: Any) -> str:
        if not isinstance(value, str):
            raise TypeError("Expected a string")
        return value

    def transform(self, chunks: Iterator[Any]) -> Iterator[str]:
        try:
            for chunk in chunks:
                yield self.invoke(chunk)
        finally:
            close = getattr(chunks, "close", None)
            if close:
                close()

    async def atransform(self, chunks: AsyncIterator[Any]) -> AsyncIterator[str]:
        try:
            async for chunk in chunks:
                yield self.invoke(chunk)
        finally:
            close = getattr(chunks, "aclose", None)
            if close:
                await close()


class JsonOutputParser(Runnable):
    def invoke(self, value: str) -> Any:
        return json.loads(value)


class OutputParserError(ValueError):
    """Model output did not conform to the configured structure."""


def _unique_json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate key")
        result[key] = value
    return result


def _invalid_json_constant(value):
    raise ValueError("invalid JSON constant")


class StructuredOutputParser(Runnable):
    """Validate JSON objects with primitive, nested object and list fields."""

    _TYPES = {str: "string", int: "integer", float: "number", bool: "boolean"}

    def __init__(self, fields: Mapping[str, Any], *, optional: tuple[str, ...] = ()):
        if not isinstance(fields, Mapping) or not fields:
            raise ValueError("fields must be a nonempty mapping")
        self._fields = dict(fields)
        if any(not isinstance(name, str) or not name for name in self._fields):
            raise ValueError("field names must be nonempty strings")
        self._field_types = {}
        for name, field_type in self._fields.items():
            if any(field_type is supported for supported in self._TYPES):
                self._field_types[name] = (False, field_type)
            elif isinstance(field_type, StructuredOutputParser):
                self._field_types[name] = (False, field_type)
            elif type(field_type) is list and len(field_type) == 1 and isinstance(field_type[0], StructuredOutputParser):
                self._field_types[name] = (True, field_type[0])
            elif get_origin(field_type) is list and len(get_args(field_type)) == 1 and any(
                get_args(field_type)[0] is supported for supported in self._TYPES
            ):
                self._field_types[name] = (True, get_args(field_type)[0])
            else:
                raise TypeError("field types must be primitives, primitive lists, nested parsers or single-parser lists")
        if not isinstance(optional, tuple) or not all(isinstance(name, str) for name in optional):
            raise TypeError("optional must be a tuple of field names")
        if len(set(optional)) != len(optional) or not set(optional) <= set(self._fields):
            raise ValueError("optional fields must be unique and declared in fields")
        self._required = tuple(name for name in self._fields if name not in optional)

    def json_schema(self) -> dict[str, Any]:
        properties = {}
        for name, (is_list, field_type) in self._field_types.items():
            schema = (field_type.json_schema() if isinstance(field_type, StructuredOutputParser)
                      else {"type": self._TYPES[field_type]})
            properties[name] = {"type": "array", "items": schema} if is_list else schema
        return {"type": "object", "properties": properties,
                "required": list(self._required), "additionalProperties": False}

    def format_instructions(self) -> str:
        """Return a JSON Schema description suitable for inclusion in a prompt."""
        return "仅返回符合以下 JSON Schema 的 JSON 对象：\n" + json.dumps(self.json_schema(), ensure_ascii=False)

    def invoke(self, value: str) -> dict[str, Any]:
        if not isinstance(value, str):
            raise TypeError("StructuredOutputParser expects a string")
        try:
            parsed = json.loads(value, object_pairs_hook=_unique_json_object, parse_constant=_invalid_json_constant)
        except (ValueError, RecursionError):
            raise OutputParserError("Invalid JSON object") from None
        self._validate_object(parsed)
        return parsed

    def _validate_object(self, parsed: Any) -> None:
        if not isinstance(parsed, dict):
            raise OutputParserError("Expected a JSON object")
        if not set(self._required) <= set(parsed):
            raise OutputParserError("Missing required fields")
        if not set(parsed) <= set(self._fields):
            raise OutputParserError("Unexpected fields")
        def matches(item: Any, expected: Any) -> bool:
            if isinstance(expected, StructuredOutputParser):
                expected._validate_object(item)
                return True
            if expected is float:
                return type(item) in (int, float) and (type(item) is int or math.isfinite(item))
            return type(item) is expected

        for name, item in parsed.items():
            is_list, expected = self._field_types[name]
            try:
                valid = (isinstance(item, list) and all(matches(element, expected) for element in item)
                         if is_list else matches(item, expected))
            except OutputParserError as exc:
                raise OutputParserError(f"Invalid field {name!r}: {exc}") from None
            if not valid:
                raise OutputParserError(f"Invalid type for field {name!r}")
