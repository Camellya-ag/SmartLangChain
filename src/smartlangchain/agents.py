"""Minimal, bounded chat tool-calling loop."""
from abc import ABC, abstractmethod
import asyncio
import http.client
from collections.abc import Callable, Mapping
from dataclasses import dataclass
import inspect
import json
import urllib.error
import urllib.request
from typing import Any
from types import MappingProxyType

from ._http import json_post_request, raise_http_error
from .core import Runnable
from .exceptions import APIConnectionError
from .messages import Message
from .model_options import ChatGenerationOptions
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


def _readonly_arguments(arguments: Mapping[str, Any]) -> Mapping[str, Any]:
    return MappingProxyType({name: tuple(value) if type(value) is list else value
                             for name, value in arguments.items()})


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

    async def acomplete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> AssistantTurn:
        """Run synchronous models in a thread unless a model provides native async."""
        return await asyncio.to_thread(self.complete, messages, tools)


class OpenAICompatibleToolModel(ToolCallingModel):
    """Chat-completions tool adapter. Does not execute tools itself."""

    def __init__(self, model: str, api_key: str, base_url: str, *, timeout: float = 30,
                 options: ChatGenerationOptions | None = None):
        if not all(isinstance(value, str) and value.strip() for value in (model, api_key, base_url)):
            raise ValueError("model, api_key and base_url must be nonempty strings")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not 0 < timeout < float("inf"):
            raise ValueError("timeout must be a positive finite number")
        if options is not None and not isinstance(options, ChatGenerationOptions):
            raise TypeError("options must be ChatGenerationOptions or None")
        self.model, self.api_key = model, api_key
        self.url, self.timeout = base_url.rstrip("/") + "/chat/completions", timeout
        self.options = options if options is not None else ChatGenerationOptions()

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> AssistantTurn:
        payload = {"model": self.model, **self.options.to_payload(), "messages": messages}
        if tools:
            payload["tools"] = tools
        request = json_post_request(self.url, json.dumps(payload).encode("utf-8"), self.api_key)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                data = json.load(response)
        except urllib.error.HTTPError as exc:
            raise_http_error(exc, "Model")
        except (OSError, http.client.HTTPException) as exc:
            raise APIConnectionError("Could not reach model API") from exc
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ValueError("Invalid tool model response") from exc
        try:
            choice = data["choices"][0]
            if choice.get("finish_reason") not in ("stop", "tool_calls"):
                raise ValueError("Model response was incomplete or filtered")
            message = choice["message"]
            if message["role"] != "assistant":
                raise ValueError("Unexpected model role")
            if message.get("refusal"):
                raise ValueError("Model refused the request")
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
                 tool_policy: Callable[[tuple[ToolExecutionRequest, ...]], bool] | None = None,
                 tool_error_handler: Callable[[ToolExecutionRequest, Exception], str] | None = None):
        if not isinstance(model, ToolCallingModel) or not isinstance(tools, ToolRegistry):
            raise TypeError("model and tools must be a ToolCallingModel and ToolRegistry")
        for limit in (max_rounds, max_tool_calls):
            if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
                raise ValueError("Limits must be positive integers")
        if system_prompt is not None and not isinstance(system_prompt, str):
            raise TypeError("system_prompt must be a string or None")
        if tool_policy is not None and (not callable(tool_policy) or inspect.iscoroutinefunction(tool_policy)):
            raise TypeError("tool_policy must be a synchronous callable or None")
        if tool_error_handler is not None and (not callable(tool_error_handler)
                                               or inspect.iscoroutinefunction(tool_error_handler)):
            raise TypeError("tool_error_handler must be a synchronous callable or None")
        self.model, self.tools = model, tools
        self.max_rounds, self.max_tool_calls, self.system_prompt = max_rounds, max_tool_calls, system_prompt
        self.tool_policy = tool_policy
        self.tool_error_handler = tool_error_handler

    def _initial_messages(self, value: str | Mapping[str, Any]) -> list[dict[str, Any]]:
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
        return messages

    def _prepare_calls(self, turn: AssistantTurn, seen_ids: set[str], count: int, round_index: int):
        if not isinstance(turn, AssistantTurn):
            raise TypeError("ToolCallingModel must return AssistantTurn")
        if not turn.tool_calls:
            return []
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
        return prepared

    def _check_policy(self, prepared) -> None:
        if self.tool_policy is not None:
            requests = tuple(ToolExecutionRequest(call.id, call.name, _readonly_arguments(request["arguments"]))
                             for call, request in prepared)
            decision = self.tool_policy(requests)
            if type(decision) is not bool:
                if inspect.iscoroutine(decision):
                    decision.close()
                raise TypeError("tool_policy must return a bool")
            if not decision:
                raise ToolExecutionDenied("Tool execution denied by policy")

    def _execute_tool(self, call, request):
        try:
            return self.tools.invoke(request)
        except Exception as exc:
            if self.tool_error_handler is None:
                raise
            return self._handle_tool_error(call, request, exc)

    def _handle_tool_error(self, call, request, exc):
        details = ToolExecutionRequest(call.id, call.name, _readonly_arguments(request["arguments"]))
        result = self.tool_error_handler(details, exc)
        if not isinstance(result, str):
            if inspect.iscoroutine(result):
                result.close()
            raise TypeError("tool_error_handler must return a string")
        return result

    async def _aexecute_tool(self, call, request):
        try:
            return await self.tools.ainvoke(request)
        except Exception as exc:
            if self.tool_error_handler is None:
                raise
            return await asyncio.to_thread(self._handle_tool_error, call, request, exc)

    @staticmethod
    def _append_calls(messages, turn, prepared) -> None:
        messages.append({"role": "assistant", "content": turn.content, "tool_calls": [
            {"id": call.id, "type": "function", "function": {"name": call.name, "arguments": call.arguments}}
            for call, _ in prepared]})

    @staticmethod
    def _append_result(messages, call, result) -> None:
        content = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False, allow_nan=False)
        messages.append({"role": "tool", "tool_call_id": call.id, "content": content})

    def invoke(self, value: str | Mapping[str, Any]) -> str:
        messages = self._initial_messages(value)
        seen_ids: set[str] = set()
        count = 0
        for round_index in range(self.max_rounds):
            turn = self.model.complete(messages, self.tools.schemas())
            prepared = self._prepare_calls(turn, seen_ids, count, round_index)
            if not prepared:
                return turn.content
            self.tools.ensure_synchronous([request for _, request in prepared])
            self._check_policy(prepared)
            self._append_calls(messages, turn, prepared)
            for call, request in prepared:
                self._append_result(messages, call, self._execute_tool(call, request))
            count += len(prepared)
        raise RuntimeError("Agent reached max_rounds")

    async def ainvoke(self, value: str | Mapping[str, Any]) -> str:
        """Yield control between model, policy and tool calls for cancellation."""
        messages = self._initial_messages(value)
        seen_ids: set[str] = set()
        count = 0
        for round_index in range(self.max_rounds):
            turn = await self.model.acomplete(messages, self.tools.schemas())
            prepared = self._prepare_calls(turn, seen_ids, count, round_index)
            if not prepared:
                return turn.content
            if self.tool_policy is not None:
                await asyncio.to_thread(self._check_policy, prepared)
            self._append_calls(messages, turn, prepared)
            for call, request in prepared:
                result = await self._aexecute_tool(call, request)
                self._append_result(messages, call, result)
            count += len(prepared)
        raise RuntimeError("Agent reached max_rounds")
