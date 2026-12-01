"""Prompt formatting."""
from collections.abc import Callable, Mapping
from copy import copy, deepcopy
from typing import Any
from .core import Runnable, as_runnable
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


class FewShotPromptTemplate(_PartialPrompt):
    """Format fixed or selected examples between an optional prefix and suffix."""

    def __init__(self, example_prompt: Runnable | Callable, examples: list[Mapping[str, Any]] | None = None, *,
                 example_selector: Runnable | Callable | None = None,
                 prefix: str = "", suffix: str = "", separator: str = "\n\n"):
        super().__init__()
        if (examples is None) == (example_selector is None):
            raise ValueError("provide exactly one of examples or example_selector")
        if not all(isinstance(value, str) for value in (prefix, suffix, separator)):
            raise TypeError("prefix, suffix and separator must be strings")
        self.example_prompt = as_runnable(example_prompt)
        self._examples = tuple(self._snapshot_examples(examples)) if examples is not None else None
        self.example_selector = as_runnable(example_selector) if example_selector is not None else None
        self.prefix, self.suffix, self.separator = prefix, suffix, separator

    @staticmethod
    def _snapshot_examples(examples: Any) -> list[dict[str, Any]]:
        if not isinstance(examples, list) or not all(isinstance(example, Mapping) for example in examples):
            raise TypeError("examples must be a list of mappings")
        return [deepcopy(dict(example)) for example in examples]

    @staticmethod
    def _text(value: Any) -> str:
        if not isinstance(value, str):
            raise TypeError("example_prompt must return a string")
        return value

    def _segments(self, value: Mapping[str, Any]) -> tuple[str | None, str | None]:
        return (self.prefix.format_map(value) if self.prefix else None,
                self.suffix.format_map(value) if self.suffix else None)

    def _assemble(self, prefix: str | None, suffix: str | None, examples: list[str]) -> str:
        parts = [prefix] if prefix is not None else []
        parts.extend(examples)
        if suffix is not None:
            parts.append(suffix)
        return self.separator.join(parts)

    def invoke(self, value: Mapping[str, Any]) -> str:
        value = self._merge_values(value)
        prefix, suffix = self._segments(value)
        examples = (self._snapshot_examples(list(self._examples)) if self._examples is not None
                    else self._snapshot_examples(self.example_selector.invoke(deepcopy(dict(value)))))
        rendered = [self._text(self.example_prompt.invoke(example)) for example in examples]
        return self._assemble(prefix, suffix, rendered)

    async def ainvoke(self, value: Mapping[str, Any]) -> str:
        value = self._merge_values(value)
        prefix, suffix = self._segments(value)
        examples = (self._snapshot_examples(list(self._examples)) if self._examples is not None
                    else self._snapshot_examples(await self.example_selector.ainvoke(deepcopy(dict(value)))))
        rendered = []
        for example in examples:
            rendered.append(self._text(await self.example_prompt.ainvoke(example)))
        return self._assemble(prefix, suffix, rendered)


class MessagesPlaceholder:
    """Insert a list of existing messages from an input mapping."""

    def __init__(self, variable_name: str, *, optional: bool = False):
        if not isinstance(variable_name, str) or not variable_name:
            raise ValueError("variable_name must be a nonempty string")
        if not isinstance(optional, bool):
            raise TypeError("optional must be a bool")
        self.variable_name = variable_name
        self.optional = optional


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
                if item.optional and item.variable_name not in value:
                    continue
                history = value[item.variable_name]
                if not isinstance(history, list) or not all(isinstance(m, Message) for m in history):
                    raise TypeError("A message placeholder must contain a list of Message objects")
                result.extend(history)
            else:
                role, template = item
                result.append(Message(role, template.format_map(value)))
        return result
