"""Minimal model adapters; no SDK dependency is required."""
import json
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from .core import Runnable
from .messages import Message, normalize_messages


class FakeChatModel(Runnable):
    def __init__(self, response: str | Callable[[str | list[Message]], str]):
        self.response = response

    def invoke(self, value: str | list[Message]) -> str:
        normalize_messages(value)
        return self.response(value) if callable(self.response) else self.response


class OpenAICompatibleChatModel(Runnable):
    """Call a compatible chat-completions endpoint. Credentials are never logged."""
    def __init__(self, model: str, api_key: str, base_url: str, timeout: float = 30):
        if not model or not api_key or not base_url:
            raise ValueError("model, api_key and base_url are required")
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        self.model, self.api_key = model, api_key
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.timeout = timeout

    def invoke(self, value: str | list[Message]) -> str:
        messages = normalize_messages(value)
        data = json.dumps({"model": self.model, "messages": [
            {"role": message.role, "content": message.content} for message in messages
        ]}).encode("utf-8")
        request = urllib.request.Request(self.url, data=data, headers={
            "Authorization": "Bearer " + self.api_key, "Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                result = json.load(response)
        except urllib.error.HTTPError as exc:
            exc.close()
            raise RuntimeError(f"Model API returned HTTP {exc.code}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError("Could not reach model API") from exc
        try:
            content = result["choices"][0]["message"]["content"]
            if not isinstance(content, str):
                raise TypeError("content must be a string")
            return content
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError("Invalid model API response") from exc

    def stream(self, value: str | list[Message]) -> Iterator[str]:
        """Yield text chunks from a Chat Completions SSE response."""
        messages = normalize_messages(value)
        data = json.dumps({"model": self.model, "stream": True, "messages": [
            {"role": message.role, "content": message.content} for message in messages
        ]}).encode("utf-8")
        request = urllib.request.Request(self.url, data=data, headers={
            "Authorization": "Bearer " + self.api_key, "Content-Type": "application/json",
            "Accept": "text/event-stream"}, method="POST")
        finished = False
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                for event in _sse_data(response):
                    if event == "[DONE]":
                        if not finished:
                            raise ValueError("Model stream ended without a completion reason")
                        return
                    try:
                        chunk = json.loads(event)
                        if not isinstance(chunk, dict) or chunk.get("error"):
                            raise ValueError
                        choices = chunk["choices"]
                        if not isinstance(choices, list):
                            raise ValueError
                        if not choices:  # Some providers send a usage-only event.
                            continue
                        if len(choices) != 1 or not isinstance(choices[0], dict):
                            raise ValueError
                        choice = choices[0]
                        if choice.get("index", 0) != 0 or finished:
                            raise ValueError
                        delta = choice["delta"]
                        if not isinstance(delta, dict) or delta.get("tool_calls") or delta.get("refusal"):
                            raise ValueError
                        content = delta.get("content")
                        if content is not None and not isinstance(content, str):
                            raise ValueError
                        reason = choice.get("finish_reason")
                        if reason is not None and reason != "stop":
                            raise ValueError
                        if reason == "stop":
                            finished = True
                    except (KeyError, TypeError, ValueError) as exc:
                        raise ValueError("Invalid or incomplete model stream") from exc
                    if content:
                        yield content
                raise ValueError("Model stream ended before [DONE]")
        except urllib.error.HTTPError as exc:
            exc.close()
            raise RuntimeError(f"Model API returned HTTP {exc.code}") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError("Could not reach model API") from exc


def _sse_data(response) -> Iterator[str]:
    """Read LF/CRLF-delimited SSE events, joining multiple data fields."""
    fields = []
    first = True
    for raw_line in response:
        try:
            line = raw_line.decode("utf-8").rstrip("\r\n")
        except UnicodeDecodeError as exc:
            raise ValueError("Invalid UTF-8 in model stream") from exc
        if first:
            line = line.removeprefix("\ufeff")
            first = False
        if not line:
            if fields:
                yield "\n".join(fields)
                fields = []
        elif line.startswith("data:"):
            field = line[5:]
            fields.append(field[1:] if field.startswith(" ") else field)
        elif line == "data":
            fields.append("")
