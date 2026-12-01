"""Minimal, bounded chat tool-calling loop."""
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass
import inspect
import json
import urllib.error
import urllib.request
from typing import Any
from types import MappingProxyType

from .core import Runnable
from .messages import Message
from .tools import ToolRegistry


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str

    def __post_init__(self):
        if not all(isinstance(value, str) and value for value in (self.id, self.name, self.arguments)):
            raise ValueError("Tool call id, name and JSON arguments must be nonempty strings")


@dataclass(frozen=True)
class ToolExecutionRequest:
    """Validated call exposed to a policy, including explicit default values."""
    id: str
    name: str
    arguments: Mapping[str, Any]


class ToolExecutionDenied(PermissionError):
    """The caller's execution policy denied a batch of tool requests."""


@dataclass(frozen=True)
class AssistantTurn:
    content: str | None
    tool_calls: tuple[ToolCall, ...] = ()

    def __post_init__(self):
        if self.content is not None and not isinstance(self.content, str):
            raise TypeError("Assistant content must be a string or None")
        if not isinstance(self.tool_calls, tuple) or not all(isinstance(call, ToolCall) for call in self.tool_calls):
            raise TypeError("tool_calls must be a tuple of ToolCall objects")
        if self.content is None and not self.tool_calls:
            raise ValueError("Assistant turn requires content or tool calls")


class ToolCallingModel(ABC):
    @abstractmethod
    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> AssistantTurn:
        """Generate a turn from chat messages and registered tool schemas."""


class OpenAICompatibleToolModel(ToolCallingModel):
    """Chat-completions tool adapter. Does not execute tools itself."""

    def __init__(self, model: str, api_key: str, base_url: str, *, timeout: float = 30):
        if not all(isinstance(value, str) and value.strip() for value in (model, api_key, base_url)):
            raise ValueError("model, api_key and base_url must be nonempty strings")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not 0 < timeout < float("inf"):
            raise ValueError("timeout must be a positive finite number")
        self.model, self.api_key = model, api_key
        self.url, self.timeout = base_url.rstrip("/") + "/chat/completions", timeout

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> AssistantTurn:
        payload = {"model": self.model, "messages": messages}
        if tools:
            payload["tools"] = tools
        request = urllib.request.Request(self.url, data=json.dumps(payload).encode("utf-8"), headers={
            "Authorization": "Bearer " + self.api_key, "Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                data = json.load(response)
        except urllib.error.HTTPError as exc:
            exc.close()
            raise RuntimeError(f"Model API returned HTTP {exc.code}") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError("Could not reach model API") from exc
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ValueError("Invalid tool model response") from exc
        try:
            choice = data["choices"][0]
            if choice.get("finish_reason") not in ("stop", "tool_calls"):
                raise ValueError("Model response was incomplete or filtered")
            message = choice["message"]
            if message["role"] != "assistant":
                raise ValueError("Unexpected model role")
            raw_calls = message.get("tool_calls") or []
            if not isinstance(raw_calls, list):
                raise ValueError("Invalid tool calls")
            calls = []
            for call in raw_calls:
                if call["type"] != "function":
                    raise ValueError("Unsupported tool call type")
                calls.append(ToolCall(call["id"], call["function"]["name"], call["function"]["arguments"]))
            if (choice["finish_reason"] == "tool_calls") != bool(calls):
                raise ValueError("Inconsistent tool response")
            return AssistantTurn(message.get("content"), tuple(calls))
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise ValueError("Invalid tool model response") from exc


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key in tool arguments")
        result[key] = value
    return result


def _invalid_constant(value: str) -> None:
    raise ValueError(f"Invalid JSON constant: {value}")


class ToolAgent(Runnable):
    """Execute registered tools until a final answer or a configured limit."""

    def __init__(self, model: ToolCallingModel, tools: ToolRegistry, *, max_rounds: int = 5,
                 max_tool_calls: int = 10, system_prompt: str | None = None,
                 tool_policy: Callable[[tuple[ToolExecutionRequest, ...]], bool] | None = None):
        if not isinstance(model, ToolCallingModel) or not isinstance(tools, ToolRegistry):
            raise TypeError("model and tools must be a ToolCallingModel and ToolRegistry")
        for limit in (max_rounds, max_tool_calls):
            if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
                raise ValueError("Limits must be positive integers")
        if system_prompt is not None and not isinstance(system_prompt, str):
            raise TypeError("system_prompt must be a string or None")
        if tool_policy is not None and (not callable(tool_policy) or inspect.iscoroutinefunction(tool_policy)):
            raise TypeError("tool_policy must be a synchronous callable or None")
        self.model, self.tools = model, tools
        self.max_rounds, self.max_tool_calls, self.system_prompt = max_rounds, max_tool_calls, system_prompt
        self.tool_policy = tool_policy

    def invoke(self, value: str | Mapping[str, Any]) -> str:
        if isinstance(value, str):
            question, history = value, []
        elif isinstance(value, Mapping):
            question, history = value["question"], value["history"]
            if not isinstance(question, str):
                raise TypeError("Agent question must be a string")
            if not isinstance(history, list) or not all(
                isinstance(message, Message) and message.role in ("user", "assistant") for message in history
            ):
                raise TypeError("Agent history must be a list of user or assistant Message objects")
        else:
            raise TypeError("ToolAgent input must be a string or question/history mapping")
        messages = []
        if self.system_prompt is not None:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.extend({"role": message.role, "content": message.content} for message in history)
        messages.append({"role": "user", "content": question})
        seen_ids: set[str] = set()
        count = 0
        for round_index in range(self.max_rounds):
            turn = self.model.complete(messages, self.tools.schemas())
            if not isinstance(turn, AssistantTurn):
                raise TypeError("ToolCallingModel must return AssistantTurn")
            if not turn.tool_calls:
                return turn.content
            if round_index == self.max_rounds - 1:
                raise RuntimeError("Agent reached max_rounds before a final answer")
            if count + len(turn.tool_calls) > self.max_tool_calls:
                raise RuntimeError("Agent exceeded max_tool_calls")
            prepared = []
            for call in turn.tool_calls:
                if call.id in seen_ids:
                    raise ValueError("Duplicate tool call id")
                seen_ids.add(call.id)
                arguments = json.loads(call.arguments, object_pairs_hook=_unique_object, parse_constant=_invalid_constant)
                request = self.tools.prepare({"name": call.name, "arguments": arguments})
                prepared.append((call, request))
            if self.tool_policy is not None:
                requests = tuple(ToolExecutionRequest(call.id, call.name, MappingProxyType(dict(request["arguments"])))
                                 for call, request in prepared)
                decision = self.tool_policy(requests)
                if type(decision) is not bool:
                    if inspect.iscoroutine(decision):
                        decision.close()
                    raise TypeError("tool_policy must return a bool")
                if not decision:
                    raise ToolExecutionDenied("Tool execution denied by policy")
            messages.append({"role": "assistant", "content": turn.content, "tool_calls": [
                {"id": call.id, "type": "function", "function": {"name": call.name, "arguments": call.arguments}}
                for call, _ in prepared]})
            for call, request in prepared:
                result = self.tools.invoke(request)
                content = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False, allow_nan=False)
                messages.append({"role": "tool", "tool_call_id": call.id, "content": content})
            count += len(prepared)
        raise RuntimeError("Agent reached max_rounds")
