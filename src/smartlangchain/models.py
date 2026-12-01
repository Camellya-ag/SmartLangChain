"""Minimal model adapters; no SDK dependency is required."""
import json
import urllib.error
import urllib.request
from collections.abc import Callable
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
