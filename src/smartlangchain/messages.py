"""Simple message types shared by prompts and chat models."""
from dataclasses import dataclass
from typing import Literal


Role = Literal["system", "user", "assistant"]


@dataclass(frozen=True)
class Message:
    """A text message with a role understood by chat-completions APIs."""

    role: Role
    content: str

    def __post_init__(self) -> None:
        if self.role not in ("system", "user", "assistant"):
            raise ValueError("Message role must be system, user, or assistant")
        if not isinstance(self.content, str):
            raise TypeError("Message content must be a string")


def normalize_messages(value: str | list[Message]) -> list[Message]:
    """Convert a plain prompt to one user message and validate message lists."""
    if isinstance(value, str):
        return [Message("user", value)]
    if not isinstance(value, list):
        raise TypeError("Model input must be a string or a list of Message objects")
    if not value:
        raise ValueError("Model messages must not be empty")
    if not all(isinstance(message, Message) for message in value):
        raise TypeError("Model messages must contain only Message objects")
    return list(value)
