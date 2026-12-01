"""Prompt formatting."""
from collections.abc import Mapping
from copy import copy
from typing import Any
from .core import Runnable
from .messages import Message, Role


class _PartialPrompt(Runnable):
    def __init__(self):
        self._partial_values: dict[str, Any] = {}

    def partial(self, **values: Any):
        """Return a new prompt with fixed inputs, without changing this prompt."""
        if any(not name for name in values):
            raise ValueError("partial variable names must be nonempty")
        if self._partial_values.keys() & values.keys():
            raise ValueError("partial variables must not be overwritten")
        result = copy(self)
        result._partial_values = {**self._partial_values, **values}
        return result

    def _merge_values(self, value: Mapping[str, Any]) -> Mapping[str, Any]:
        if not isinstance(value, Mapping):
            raise TypeError(f"{type(self).__name__} expects a mapping")
        if not self._partial_values:
            return value
        if self._partial_values.keys() & value.keys():
            raise ValueError("input must not overwrite partial variables")
        return {**self._partial_values, **value}


class PromptTemplate(_PartialPrompt):
    def __init__(self, template: str):
        super().__init__()
        self.template = template

    def invoke(self, value: Mapping[str, Any]) -> str:
        return self.template.format_map(self._merge_values(value))


class MessagesPlaceholder:
    """Insert a list of existing messages from an input mapping."""

    def __init__(self, variable_name: str):
        if not isinstance(variable_name, str) or not variable_name:
            raise ValueError("variable_name must be a nonempty string")
        self.variable_name = variable_name


class ChatPromptTemplate(_PartialPrompt):
    """Format role/template pairs and insert existing conversation messages."""

    def __init__(self, messages: list[tuple[Role, str] | MessagesPlaceholder]):
        super().__init__()
        self.messages = tuple(messages)
        if not self.messages:
            raise ValueError("A chat prompt needs at least one message template")
        for item in self.messages:
            if isinstance(item, MessagesPlaceholder):
                continue
            if not isinstance(item, tuple) or len(item) != 2:
                raise TypeError("Each template must be a (role, template) tuple or MessagesPlaceholder")
            role, template = item
            Message(role, template)  # Validate roles and template types at construction.

    def invoke(self, value: Mapping[str, Any]) -> list[Message]:
        value = self._merge_values(value)
        result = []
        for item in self.messages:
            if isinstance(item, MessagesPlaceholder):
                history = value[item.variable_name]
                if not isinstance(history, list) or not all(isinstance(m, Message) for m in history):
                    raise TypeError("A message placeholder must contain a list of Message objects")
                result.extend(history)
            else:
                role, template = item
                result.append(Message(role, template.format_map(value)))
        return result
