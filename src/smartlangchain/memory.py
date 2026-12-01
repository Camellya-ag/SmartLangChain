"""Explicit session histories and a runnable that manages conversational turns."""
from abc import ABC, abstractmethod
import asyncio
from collections.abc import AsyncIterator, Iterator, Mapping
from contextlib import closing
import math
from numbers import Real
from os import PathLike, fspath
from os.path import abspath
import sqlite3
from typing import Any

from .core import Runnable, as_runnable
from .documents import Document
from .messages import Message


class ChatHistoryStore(ABC):
    """Storage interface for conversations. Implementations define durability."""

    @abstractmethod
    def get_messages(self, session_id: str) -> list[Message]:
        """Return a snapshot in chronological order, or an empty list."""

    def get_recent_messages(self, session_id: str, max_turns: int) -> list[Message]:
        """Return the most recent complete turns; stores may optimize this operation."""
        _validate_max_turns(max_turns)
        messages = self.get_messages(session_id)
        return messages[-2 * max_turns:] if max_turns else []

    @abstractmethod
    def append_turn(self, session_id: str, user: Message, assistant: Message) -> None:
        """Append both messages as a single completed turn."""

    @abstractmethod
    def clear(self, session_id: str) -> None:
        """Remove one session's history."""


def _validate_session_id(session_id: str) -> None:
    if not isinstance(session_id, str) or not session_id.strip():
        raise ValueError("session_id must be a nonempty string")


def _validate_max_turns(max_turns: int) -> None:
    if isinstance(max_turns, bool) or not isinstance(max_turns, int) or max_turns < 0:
        raise ValueError("max_turns must be a nonnegative integer")


def _validate_turn(user: Message, assistant: Message) -> None:
    if not isinstance(user, Message) or user.role != "user":
        raise ValueError("user must be a user Message")
    if not isinstance(assistant, Message) or assistant.role != "assistant":
        raise ValueError("assistant must be an assistant Message")


class _RetrievalEvents:
    def __init__(self):
        self.parts: list[str] = []
        self.saw_query = self.saw_sources = self.saw_end = False

    def accept(self, event: Any) -> bool:
        if not isinstance(event, dict) or "type" not in event or self.saw_end:
            raise ValueError("Invalid retrieval event sequence")
        kind = event["type"]
        if kind == "query":
            if self.saw_query or self.saw_sources or set(event) != {"type", "text"} or not isinstance(event["text"], str):
                raise ValueError("Invalid retrieval query event")
            self.saw_query = True
        elif kind == "sources":
            if (self.saw_sources or set(event) != {"type", "documents"} or not isinstance(event["documents"], list)
                    or not all(isinstance(doc, Document) for doc in event["documents"])):
                raise ValueError("Invalid retrieval sources event")
            self.saw_sources = True
        elif kind == "delta":
            if not self.saw_sources or set(event) != {"type", "text"} or not isinstance(event["text"], str):
                raise ValueError("Invalid retrieval delta event")
            self.parts.append(event["text"])
        elif kind == "end":
            if not self.saw_sources or set(event) != {"type"}:
                raise ValueError("Invalid retrieval end event")
            self.saw_end = True
            return False
        else:
            raise ValueError("Unknown retrieval event type")
        return True

    def answer(self) -> str:
        if not self.saw_end:
            raise ValueError("Retrieval stream ended without an end event")
        return "".join(self.parts)


class InMemoryChatHistory(ChatHistoryStore):
    """Process-local history store; not persistent or safe for concurrent access."""

    def __init__(self) -> None:
        self._sessions: dict[str, list[Message]] = {}

    def get_messages(self, session_id: str) -> list[Message]:
        _validate_session_id(session_id)
        return list(self._sessions.get(session_id, []))

    def get_recent_messages(self, session_id: str, max_turns: int) -> list[Message]:
        _validate_session_id(session_id)
        _validate_max_turns(max_turns)
        return list(self._sessions.get(session_id, [])[-2 * max_turns:]) if max_turns else []

    def append_turn(self, session_id: str, user: Message, assistant: Message) -> None:
        _validate_session_id(session_id)
        _validate_turn(user, assistant)
        self._sessions.setdefault(session_id, []).extend([user, assistant])

    def clear(self, session_id: str) -> None:
        _validate_session_id(session_id)
        self._sessions.pop(session_id, None)


class SQLiteChatHistory(ChatHistoryStore):
    """File-backed history. Each operation uses its own SQLite connection."""

    def __init__(self, path: str | PathLike[str], timeout: float = 5.0) -> None:
        path = fspath(path)
        if not isinstance(path, str) or not path.strip() or path == ":memory:" or path.startswith("file:"):
            raise ValueError("path must be a nonempty SQLite file path, not an SQLite URI or :memory:")
        if isinstance(timeout, bool) or not isinstance(timeout, Real):
            raise ValueError("timeout must be a positive finite number")
        try:
            timeout = float(timeout)
        except OverflowError as exc:
            raise ValueError("timeout must be a positive finite number") from exc
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be a positive finite number")
        self.path, self.timeout = abspath(path), timeout
        with closing(self._connect()) as connection, connection:
            connection.execute("""CREATE TABLE IF NOT EXISTS smartlangchain_turns (
                id INTEGER PRIMARY KEY,
                session_id TEXT NOT NULL,
                user_content TEXT NOT NULL,
                assistant_content TEXT NOT NULL
            )""")
            connection.execute("""CREATE INDEX IF NOT EXISTS smartlangchain_turns_session_id
                ON smartlangchain_turns (session_id, id)""")

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=self.timeout)

    def get_messages(self, session_id: str) -> list[Message]:
        _validate_session_id(session_id)
        with closing(self._connect()) as connection:
            turns = connection.execute(
                "SELECT user_content, assistant_content FROM smartlangchain_turns "
                "WHERE session_id = ? ORDER BY id", (session_id,)).fetchall()
        return [message for user, assistant in turns
                for message in (Message("user", user), Message("assistant", assistant))]

    def get_recent_messages(self, session_id: str, max_turns: int) -> list[Message]:
        _validate_session_id(session_id)
        _validate_max_turns(max_turns)
        if not max_turns:
            return []
        with closing(self._connect()) as connection:
            turns = connection.execute(
                "SELECT user_content, assistant_content FROM smartlangchain_turns "
                "WHERE session_id = ? ORDER BY id DESC LIMIT ?",
                (session_id, min(max_turns, 2**63 - 1))).fetchall()
        return [message for user, assistant in reversed(turns)
                for message in (Message("user", user), Message("assistant", assistant))]

    def append_turn(self, session_id: str, user: Message, assistant: Message) -> None:
        _validate_session_id(session_id)
        _validate_turn(user, assistant)
        with closing(self._connect()) as connection, connection:
            connection.execute(
                "INSERT INTO smartlangchain_turns (session_id, user_content, assistant_content) VALUES (?, ?, ?)",
                (session_id, user.content, assistant.content))

    def clear(self, session_id: str) -> None:
        _validate_session_id(session_id)
        with closing(self._connect()) as connection, connection:
            connection.execute("DELETE FROM smartlangchain_turns WHERE session_id = ?", (session_id,))


class RunnableWithMessageHistory(Runnable):
    """Add prior turns to a mapping input and save successful text responses.

    The session key is consumed by the wrapper, not passed to the wrapped chain.
    History is injected under history_key; the user input is read from input_key.
    """

    def __init__(self, runnable: Runnable, store: ChatHistoryStore, *,
                 input_key: str = "question", history_key: str = "history",
                 session_key: str = "session_id", max_turns: int | None = None,
                 output_key: str | None = None):
        self.runnable = as_runnable(runnable)
        if not isinstance(store, ChatHistoryStore):
            raise TypeError("store must be a ChatHistoryStore")
        keys = (input_key, history_key, session_key)
        if any(not isinstance(key, str) or not key for key in keys) or len(set(keys)) != 3:
            raise ValueError("input_key, history_key and session_key must be distinct nonempty strings")
        if max_turns is not None and (isinstance(max_turns, bool) or not isinstance(max_turns, int) or max_turns < 0):
            raise ValueError("max_turns must be a nonnegative integer or None")
        if output_key is not None and (not isinstance(output_key, str) or not output_key):
            raise ValueError("output_key must be a nonempty string or None")
        self.store, self.input_key, self.history_key = store, input_key, history_key
        self.session_key, self.max_turns = session_key, max_turns
        self.output_key = output_key

    def _validate_input(self, value: Mapping[str, Any]) -> tuple[str, str, dict[str, Any]]:
        if not isinstance(value, Mapping):
            raise TypeError("RunnableWithMessageHistory expects a mapping")
        session_id = value[self.session_key]
        _validate_session_id(session_id)
        if self.history_key in value:
            raise ValueError("history is managed by RunnableWithMessageHistory")
        question = value[self.input_key]
        if not isinstance(question, str):
            raise TypeError("The user input must be a string")
        chain_input = dict(value)
        del chain_input[self.session_key]
        return session_id, question, chain_input

    def _inject_history(self, chain_input: dict[str, Any], history: list[Message]) -> dict[str, Any]:
        if self.max_turns is not None:
            history = history[-2 * self.max_turns:] if self.max_turns else []
        chain_input[self.history_key] = list(history)
        return chain_input

    def _load_history(self, session_id: str) -> list[Message]:
        if self.max_turns is None:
            return self.store.get_messages(session_id)
        return self.store.get_recent_messages(session_id, self.max_turns)

    @staticmethod
    def _turn(question: str, answer: Any) -> tuple[Message, Message]:
        if not isinstance(answer, str):
            raise TypeError("The wrapped runnable must return a string")
        return Message("user", question), Message("assistant", answer)

    def _output_text(self, result: Any) -> str:
        if self.output_key is not None:
            if not isinstance(result, Mapping):
                raise TypeError("The wrapped runnable must return a mapping when output_key is set")
            result = result[self.output_key]
        if not isinstance(result, str):
            raise TypeError("The wrapped runnable answer must be a string")
        return result

    def invoke(self, value: Mapping[str, Any]) -> Any:
        session_id, question, chain_input = self._validate_input(value)
        self._inject_history(chain_input, self._load_history(session_id))
        result = self.runnable.invoke(chain_input)
        self.store.append_turn(session_id, *self._turn(question, self._output_text(result)))
        return result

    def stream(self, value: Mapping[str, Any]) -> Iterator[str]:
        """Stream text and save a turn only after the upstream completes successfully."""
        if self.output_key is not None:
            raise NotImplementedError("Streaming structured outputs with output_key is not supported")
        session_id, question, chain_input = self._validate_input(value)
        self._inject_history(chain_input, self._load_history(session_id))
        chunks = iter(self.runnable.stream(chain_input))
        parts: list[str] = []
        try:
            for chunk in chunks:
                if not isinstance(chunk, str):
                    raise TypeError("The wrapped runnable must stream strings")
                parts.append(chunk)
                yield chunk
        finally:
            close = getattr(chunks, "close", None)
            if close:
                close()
        self.store.append_turn(session_id, *self._turn(question, "".join(parts)))

    def stream_events(self, value: Mapping[str, Any]) -> Iterator[dict[str, Any]]:
        """Forward retrieval events; only emit end after the complete answer is stored."""
        if self.output_key != "answer":
            raise ValueError("stream_events requires output_key='answer'")
        stream_events = getattr(self.runnable, "stream_events", None)
        if not callable(stream_events):
            raise TypeError("wrapped runnable does not support stream_events")
        session_id, question, chain_input = self._validate_input(value)
        self._inject_history(chain_input, self._load_history(session_id))
        events = iter(stream_events(chain_input))
        validator = _RetrievalEvents()
        try:
            for event in events:
                if validator.accept(event):
                    yield event
        finally:
            close = getattr(events, "close", None)
            if close:
                close()
        self.store.append_turn(session_id, *self._turn(question, validator.answer()))
        yield {"type": "end"}

    async def ainvoke(self, value: Mapping[str, Any]) -> Any:
        session_id, question, chain_input = self._validate_input(value)
        history = await asyncio.to_thread(self._load_history, session_id)
        self._inject_history(chain_input, history)
        result = await self.runnable.ainvoke(chain_input)
        user, assistant = self._turn(question, self._output_text(result))
        await asyncio.to_thread(self.store.append_turn, session_id, user, assistant)
        return result

    async def astream(self, value: Mapping[str, Any]) -> AsyncIterator[str]:
        """Forward async text chunks and store only a successfully completed turn."""
        if self.output_key is not None:
            raise NotImplementedError("Streaming structured outputs with output_key is not supported")
        session_id, question, chain_input = self._validate_input(value)
        history = await asyncio.to_thread(self._load_history, session_id)
        self._inject_history(chain_input, history)
        chunks = self.runnable.astream(chain_input)
        parts: list[str] = []
        try:
            async for chunk in chunks:
                if not isinstance(chunk, str):
                    raise TypeError("The wrapped runnable must stream strings")
                parts.append(chunk)
                yield chunk
        finally:
            close = getattr(chunks, "aclose", None)
            if close:
                await close()
        user, assistant = self._turn(question, "".join(parts))
        await asyncio.to_thread(self.store.append_turn, session_id, user, assistant)

    async def astream_events(self, value: Mapping[str, Any]) -> AsyncIterator[dict[str, Any]]:
        """Forward async retrieval events and emit end after the turn is stored."""
        if self.output_key != "answer":
            raise ValueError("astream_events requires output_key='answer'")
        stream_events = getattr(self.runnable, "astream_events", None)
        if not callable(stream_events):
            raise TypeError("wrapped runnable does not support astream_events")
        session_id, question, chain_input = self._validate_input(value)
        history = await asyncio.to_thread(self._load_history, session_id)
        self._inject_history(chain_input, history)
        events = stream_events(chain_input)
        validator = _RetrievalEvents()
        try:
            async for event in events:
                if validator.accept(event):
                    yield event
        finally:
            close = getattr(events, "aclose", None)
            if close:
                await close()
        user, assistant = self._turn(question, validator.answer())
        await asyncio.to_thread(self.store.append_turn, session_id, user, assistant)
        yield {"type": "end"}
