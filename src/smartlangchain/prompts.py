"""Prompt formatting."""
from collections.abc import Mapping
from typing import Any
from .core import Runnable
from .messages import Message, Role


class PromptTemplate(Runnable):
    def __init__(self, template: str):
        self.template = template

    def invoke(self, value: Mapping[str, Any]) -> str:
        if not isinstance(value, Mapping):
            raise TypeError("PromptTemplate expects a mapping")
        return self.template.format_map(value)


class MessagesPlaceholder:
    """Insert a list of existing messages from an input mapping."""

    def __init__(self, variable_name: str):
        if not isinstance(variable_name, str) or not variable_name:
            raise ValueError("variable_name must be a nonempty string")
        self.variable_name = variable_name


class ChatPromptTemplate(Runnable):
    """Format role/template pairs and insert existing conversation messages."""

    def __init__(self, messages: list[tuple[Role, str] | MessagesPlaceholder]):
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
        if not isinstance(value, Mapping):
            raise TypeError("ChatPromptTemplate expects a mapping")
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
