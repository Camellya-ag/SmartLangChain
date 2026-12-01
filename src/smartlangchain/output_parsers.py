"""Parsers for text returned by models."""
import json
from collections.abc import Iterator
from typing import Any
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


class JsonOutputParser(Runnable):
    def invoke(self, value: str) -> Any:
        return json.loads(value)
