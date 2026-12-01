"""Parsers for text returned by models."""
import json
from typing import Any
from .core import Runnable


class StringOutputParser(Runnable):
    def invoke(self, value: Any) -> str:
        if not isinstance(value, str):
            raise TypeError("Expected a string")
        return value


class JsonOutputParser(Runnable):
    def invoke(self, value: str) -> Any:
        return json.loads(value)
