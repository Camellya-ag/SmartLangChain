"""Explicit session histories and a runnable that manages conversational turns."""
from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any

from .core import Runnable, as_runnable
from .messages import Message


class ChatHistoryStore(ABC):
    """Storage interface for conversations. Implementations define durability."""

    @abstractmethod
    def get_messages(self, session_id: str) -> list[Message]:
        """Return a snapshot in chronological order, or an empty list."""

    @abstractmethod
    def append_turn(self, session_id: str, user: Message, assistant: Message) -> None:
        """Append both messages as a single completed turn."""

    @abstractmethod
    def clear(self, session_id: str) -> None:
        """Remove one session's history."""


def _validate_session_id(session_id: str) -> None:
    if not isinstance(session_id, str) or not session_id.strip():
        raise ValueError("session_id must be a nonempty string")


class InMemoryChatHistory(ChatHistoryStore):
    """Process-local history store; not persistent or safe for concurrent access."""

    def __init__(self) -> None:
        self._sessions: dict[str, list[Message]] = {}

    def get_messages(self, session_id: str) -> list[Message]:
        _validate_session_id(session_id)
        return list(self._sessions.get(session_id, []))

    def append_turn(self, session_id: str, user: Message, assistant: Message) -> None:
        _validate_session_id(session_id)
        if not isinstance(user, Message) or user.role != "user":
            raise ValueError("user must be a user Message")
        if not isinstance(assistant, Message) or assistant.role != "assistant":
            raise ValueError("assistant must be an assistant Message")
        self._sessions.setdefault(session_id, []).extend([user, assistant])

    def clear(self, session_id: str) -> None:
        _validate_session_id(session_id)
        self._sessions.pop(session_id, None)


class RunnableWithMessageHistory(Runnable):
    """Add prior turns to a mapping input and save successful text responses.

    The session key is consumed by the wrapper, not passed to the wrapped chain.
    History is injected under history_key; the user input is read from input_key.
    """

    def __init__(self, runnable: Runnable, store: ChatHistoryStore, *,
                 input_key: str = "question", history_key: str = "history",
                 session_key: str = "session_id", max_turns: int | None = None):
        self.runnable = as_runnable(runnable)
        if not isinstance(store, ChatHistoryStore):
            raise TypeError("store must be a ChatHistoryStore")
        keys = (input_key, history_key, session_key)
        if any(not isinstance(key, str) or not key for key in keys) or len(set(keys)) != 3:
            raise ValueError("input_key, history_key and session_key must be distinct nonempty strings")
        if max_turns is not None and (isinstance(max_turns, bool) or not isinstance(max_turns, int) or max_turns < 0):
            raise ValueError("max_turns must be a nonnegative integer or None")
        self.store, self.input_key, self.history_key = store, input_key, history_key
        self.session_key, self.max_turns = session_key, max_turns

    def invoke(self, value: Mapping[str, Any]) -> str:
        if not isinstance(value, Mapping):
            raise TypeError("RunnableWithMessageHistory expects a mapping")
        session_id = value[self.session_key]
        _validate_session_id(session_id)
        if self.history_key in value:
            raise ValueError("history is managed by RunnableWithMessageHistory")
        question = value[self.input_key]
        if not isinstance(question, str):
            raise TypeError("The user input must be a string")
        history = self.store.get_messages(session_id)
        if self.max_turns is not None:
            history = history[-2 * self.max_turns:] if self.max_turns else []
        chain_input = dict(value)
        del chain_input[self.session_key]
        chain_input[self.history_key] = list(history)
        answer = self.runnable.invoke(chain_input)
        if not isinstance(answer, str):
            raise TypeError("The wrapped runnable must return a string")
        self.store.append_turn(session_id, Message("user", question), Message("assistant", answer))
        return answer
