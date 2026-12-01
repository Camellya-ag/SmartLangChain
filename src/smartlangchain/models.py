"""Minimal model adapters; no SDK dependency is required."""
import asyncio
import http.client
import json
import threading
import urllib.error
import urllib.request
from collections.abc import AsyncIterator, Callable, Iterator
from ._http import json_post_request, raise_http_error
from .core import Runnable, _completed_result, _is_async_callable
from .exceptions import APIConnectionError, ModelResponseError
from .messages import Message, normalize_messages
from .model_options import ChatGenerationOptions


class FakeChatModel(Runnable):
    def __init__(self, response: str | Callable[[str | list[Message]], str]):
        if not isinstance(response, str) and not callable(response):
            raise TypeError("FakeChatModel response must be a string or callable")
        if callable(response) and _is_async_callable(response):
            raise TypeError("FakeChatModel requires a synchronous response callable")
        self.response = response

    def invoke(self, value: str | list[Message]) -> str:
        normalize_messages(value)
        result = _completed_result(self.response(value)) if callable(self.response) else self.response
        if not isinstance(result, str):
            raise TypeError("FakeChatModel response callable must return a string")
        return result


class FakeSequenceChatModel(Runnable):
    """Return scripted responses in order, with optional cycling."""

    def __init__(self, responses: list[str] | tuple[str, ...], *, repeat: bool = False):
        if (not isinstance(responses, (list, tuple)) or not responses
                or not all(isinstance(response, str) for response in responses)):
            raise ValueError("responses must be a nonempty list or tuple of strings")
        if not isinstance(repeat, bool):
            raise TypeError("repeat must be a bool")
        self._responses, self.repeat = tuple(responses), repeat
        self._index = 0
        self._lock = threading.Lock()

    def invoke(self, value: str | list[Message]) -> str:
        normalize_messages(value)
        with self._lock:
            if self._index >= len(self._responses):
                if not self.repeat:
                    raise RuntimeError("FakeSequenceChatModel responses are exhausted")
                self._index = 0
            response = self._responses[self._index]
            self._index += 1
            return response

    def reset(self) -> None:
        """Start again at the first response."""
        with self._lock:
            self._index = 0


class OpenAICompatibleChatModel(Runnable):
    """Call a compatible chat-completions endpoint. Credentials are never logged."""
    def __init__(self, model: str, api_key: str, base_url: str, timeout: float = 30, *,
                 options: ChatGenerationOptions | None = None):
        if not all(isinstance(value, str) and value.strip() for value in (model, api_key, base_url)):
            raise ValueError("model, api_key and base_url must be nonempty strings")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not 0 < timeout < float("inf"):
            raise ValueError("timeout must be a positive finite number")
        if options is not None and not isinstance(options, ChatGenerationOptions):
            raise TypeError("options must be ChatGenerationOptions or None")
        self.model, self.api_key = model, api_key
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.timeout = timeout
        self.options = options if options is not None else ChatGenerationOptions()

    def invoke(self, value: str | list[Message]) -> str:
        messages = normalize_messages(value)
        data = json.dumps({"model": self.model, **self.options.to_payload(), "messages": [
            {"role": message.role, "content": message.content} for message in messages
        ]}).encode("utf-8")
        request = json_post_request(self.url, data, self.api_key)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                result = json.load(response)
        except urllib.error.HTTPError as exc:
            raise_http_error(exc, "Model")
        except (OSError, http.client.HTTPException) as exc:
            raise APIConnectionError("Could not reach model API") from exc
        except (json.JSONDecodeError, UnicodeDecodeError):
            raise ModelResponseError("invalid_response") from None
        try:
            choice = result["choices"][0]
            if not isinstance(choice, dict) or not isinstance(choice["message"], dict):
                raise TypeError("choice and message must be objects")
            message = choice["message"]
        except (KeyError, IndexError, TypeError):
            raise ModelResponseError("invalid_response") from None
        reason = choice.get("finish_reason")
        if reason is not None and reason != "stop":
            known = reason if reason in ("length", "content_filter", "tool_calls") else "unexpected_finish"
            raise ModelResponseError(known)
        if message.get("role") not in (None, "assistant"):
            raise ModelResponseError("unexpected_role")
        if message.get("refusal"):
            raise ModelResponseError("refusal")
        if message.get("tool_calls"):
            raise ModelResponseError("tool_calls")
        content = message.get("content")
        if not isinstance(content, str):
            raise ModelResponseError("invalid_response")
        return content

    def stream(self, value: str | list[Message]) -> Iterator[str]:
        """Yield text chunks from a Chat Completions SSE response."""
        messages = normalize_messages(value)
        data = json.dumps({"model": self.model, **self.options.to_payload(), "stream": True, "messages": [
            {"role": message.role, "content": message.content} for message in messages
        ]}).encode("utf-8")
        request = json_post_request(self.url, data, self.api_key, stream=True)
        finished = False
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                for event in _sse_data(response):
                    if event == "[DONE]":
                        if not finished:
                            raise ModelResponseError("incomplete_stream")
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
                        if not isinstance(delta, dict):
                            raise ValueError
                        if delta.get("role") not in (None, "assistant"):
                            raise ModelResponseError("unexpected_role")
                        if delta.get("tool_calls"):
                            raise ModelResponseError("tool_calls")
                        if delta.get("refusal"):
                            raise ModelResponseError("refusal")
                        content = delta.get("content")
                        if content is not None and not isinstance(content, str):
                            raise ValueError
                        reason = choice.get("finish_reason")
                        if reason is not None and reason != "stop":
                            known = reason if reason in ("length", "content_filter", "tool_calls") else "unexpected_finish"
                            raise ModelResponseError(known)
                        if reason == "stop":
                            finished = True
                    except ModelResponseError:
                        raise
                    except (KeyError, TypeError, ValueError):
                        raise ModelResponseError("invalid_response") from None
                    if content:
                        yield content
                raise ModelResponseError("incomplete_stream")
        except urllib.error.HTTPError as exc:
            raise_http_error(exc, "Model")
        except (OSError, http.client.HTTPException) as exc:
            raise APIConnectionError("Could not reach model API") from exc

    async def astream(self, value: str | list[Message]) -> AsyncIterator[str]:
        """Read the synchronous HTTP stream in worker threads without blocking the event loop."""
        iterator = self.stream(value)
        lock = threading.Lock()
        state = {"reading": False, "stopped": False}
        sentinel = object()

        def advance():
            try:
                return next(iterator, sentinel)
            finally:
                with lock:
                    try:
                        if state["stopped"]:
                            iterator.close()
                    finally:
                        state["reading"] = False

        def consume_result(task):
            if not task.cancelled():
                task.exception()

        try:
            while True:
                with lock:
                    state["reading"] = True
                task = asyncio.create_task(asyncio.to_thread(advance))
                task.add_done_callback(consume_result)
                chunk = await asyncio.shield(task)
                if chunk is sentinel:
                    break
                yield chunk
        finally:
            with lock:
                state["stopped"] = True
                close_now = not state["reading"]
            if close_now:
                await asyncio.to_thread(iterator.close)


def _sse_data(response) -> Iterator[str]:
    """Read LF/CRLF-delimited SSE events, joining multiple data fields."""
    fields = []
    first = True
    for raw_line in response:
        try:
            line = raw_line.decode("utf-8").rstrip("\r\n")
        except UnicodeDecodeError:
            raise ModelResponseError("invalid_response") from None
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
