"""Prompt formatting."""
from collections.abc import Mapping
from typing import Any
from .core import Runnable


class PromptTemplate(Runnable):
    def __init__(self, template: str):
        self.template = template

    def invoke(self, value: Mapping[str, Any]) -> str:
        if not isinstance(value, Mapping):
            raise TypeError("PromptTemplate expects a mapping")
        return self.template.format_map(value)
