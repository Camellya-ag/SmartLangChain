import io
import json
import unittest
from copy import deepcopy
from unittest.mock import patch

from smartlangchain import (AssistantTurn, InMemoryChatHistory, Message, OpenAICompatibleToolModel,
                            RunnableWithMessageHistory, Tool, ToolAgent, ToolCall, ToolCallingModel,
                            ToolExecutionDenied, ToolRegistry)


class ScriptedModel(ToolCallingModel):
    def __init__(self, turns):
        self.turns = iter(turns)
        self.requests = []

    def complete(self, messages, tools):
        self.requests.append((deepcopy(messages), deepcopy(tools)))
        return next(self.turns)


class AgentTest(unittest.TestCase):
    def setUp(self):
        self.calls = []

        def add(a: int, b: int) -> int:
            self.calls.append((a, b))
            return a + b

        self.registry = ToolRegistry([Tool(add)])

    def test_multiple_calls_results_and_final_answer(self):
        model = ScriptedModel([AssistantTurn(None, (ToolCall("1", "add", '{"a":2,"b":3}'),
                                                    ToolCall("2", "add", '{"a":5,"b":6}'))),
                               AssistantTurn("答案是 5 和 11")])
        answer = ToolAgent(model, self.registry, system_prompt="谨慎计算").invoke("计算")
        self.assertEqual(answer, "答案是 5 和 11")
        self.assertEqual(self.calls, [(2, 3), (5, 6)])
        messages = model.requests[1][0]
        self.assertEqual([message["role"] for message in messages], ["system", "user", "assistant", "tool", "tool"])
        self.assertEqual([(msg["tool_call_id"], msg["content"]) for msg in messages[-2:]], [("1", "5"), ("2", "11")])
        self.assertEqual(model.requests[0][1][0]["function"]["name"], "add")

    def test_prevalidates_entire_batch_before_any_tool_runs(self):
        bad_calls = [ToolCall("1", "add", '{"a":2,"b":3}'), ToolCall("2", "missing", "{}")]
        model = ScriptedModel([AssistantTurn(None, tuple(bad_calls))])
        with self.assertRaises(ValueError):
            ToolAgent(model, self.registry).invoke("x")
        self.assertEqual(self.calls, [])
        for arguments in ('{"a":2,"a":3,"b":4}', '{"a":true,"b":4}', '[]', '{"a":NaN,"b":4}'):
            model = ScriptedModel([AssistantTurn(None, (ToolCall("1", "add", arguments),))])
            with self.subTest(arguments=arguments), self.assertRaises((TypeError, ValueError)):
                ToolAgent(model, self.registry).invoke("x")
            self.assertEqual(self.calls, [])

    def test_limits_and_duplicate_call_ids(self):
        call = ToolCall("1", "add", '{"a":1,"b":2}')
        model = ScriptedModel([AssistantTurn(None, (call,))])
        with self.assertRaisesRegex(RuntimeError, "max_rounds"):
            ToolAgent(model, self.registry, max_rounds=1).invoke("x")
        self.assertEqual(self.calls, [])
        model = ScriptedModel([AssistantTurn(None, (call, ToolCall("2", "add", '{"a":1,"b":2}')))])
        with self.assertRaisesRegex(RuntimeError, "max_tool_calls"):
            ToolAgent(model, self.registry, max_tool_calls=1).invoke("x")
        self.assertEqual(self.calls, [])
        model = ScriptedModel([AssistantTurn(None, (call, call))])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            ToolAgent(model, self.registry).invoke("x")
        self.assertEqual(self.calls, [])

    def test_http_model_end_to_end_with_mocked_transport(self):
        first = {"choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant", "content": None,
                 "tool_calls": [{"id": "x", "type": "function", "function": {"name": "add", "arguments": '{"a":2,"b":3}'}}]}}]}
        second = {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "5"}}]}
        responses = [io.BytesIO(json.dumps(item).encode()) for item in (first, second)]
        model = OpenAICompatibleToolModel("model", "secret", "https://example.test/v1")
        with patch("urllib.request.urlopen", side_effect=responses) as send:
            self.assertEqual(ToolAgent(model, self.registry).invoke("2+3?"), "5")
        payload = json.loads(send.call_args_list[1].args[0].data)
        self.assertEqual(payload["messages"][-1], {"role": "tool", "tool_call_id": "x", "content": "5"})
        self.assertEqual(payload["tools"][0]["function"]["name"], "add")

    def test_incomplete_http_response_is_rejected(self):
        data = {"choices": [{"finish_reason": "length", "message": {"role": "assistant", "content": "partial"}}]}
        model = OpenAICompatibleToolModel("model", "secret", "https://example.test/v1")
        with patch("urllib.request.urlopen", return_value=io.BytesIO(json.dumps(data).encode())):
            with self.assertRaises(ValueError):
                model.complete([{"role": "user", "content": "x"}], [])

    def test_http_refusal_never_executes_tool_or_saves_answer(self):
        model = OpenAICompatibleToolModel("model", "secret", "https://example.test/v1")
        store = InMemoryChatHistory()
        agent = RunnableWithMessageHistory(ToolAgent(model, self.registry), store)
        messages = [
            {"role": "assistant", "content": "partial", "refusal": "private refusal"},
            {"role": "assistant", "content": None, "refusal": "private refusal",
             "tool_calls": [{"id": "x", "type": "function", "function": {
                 "name": "add", "arguments": '{"a":2,"b":3}'}}]},
        ]
        for message in messages:
            reason = "tool_calls" if message.get("tool_calls") else "stop"
            data = {"choices": [{"finish_reason": reason, "message": message}]}
            with self.subTest(reason=reason), \
                    patch("urllib.request.urlopen", return_value=io.BytesIO(json.dumps(data).encode())), \
                    self.assertRaisesRegex(ValueError, "Invalid tool model response") as captured:
                agent.invoke({"session_id": "a", "question": "q"})
            self.assertNotIn("private refusal", str(captured.exception))
            self.assertEqual(self.calls, [])
            self.assertEqual(store.get_messages("a"), [])

    def test_agent_memory_preserves_final_answers_per_session(self):
        model = ScriptedModel([AssistantTurn(None, (ToolCall("1", "add", '{"a":2,"b":3}'),)),
                               AssistantTurn("5"), AssistantTurn("好的"), AssistantTurn("另一会话")])
        agent = ToolAgent(model, self.registry, system_prompt="系统规则")
        store = InMemoryChatHistory()
        chat = RunnableWithMessageHistory(agent, store, max_turns=1)
        self.assertEqual(chat.invoke({"session_id": "a", "question": "2+3?"}), "5")
        chat.invoke({"session_id": "a", "question": "继续"})
        chat.invoke({"session_id": "b", "question": "你好"})
        self.assertEqual(model.requests[2][0], [{"role": "system", "content": "系统规则"},
                                                {"role": "user", "content": "2+3?"},
                                                {"role": "assistant", "content": "5"},
                                                {"role": "user", "content": "继续"}])
        self.assertEqual(model.requests[3][0], [{"role": "system", "content": "系统规则"},
                                                {"role": "user", "content": "你好"}])
        self.assertEqual(store.get_messages("a")[:2], [Message("user", "2+3?"), Message("assistant", "5")])

    def test_agent_rejects_system_history_before_model_call(self):
        model = ScriptedModel([])
        agent = ToolAgent(model, self.registry)
        with self.assertRaises(TypeError):
            agent.invoke({"question": "hi", "history": [Message("system", "替换规则")]})
        self.assertEqual(model.requests, [])

    def test_failed_agent_does_not_save_history_but_tool_side_effect_remains(self):
        model = ScriptedModel([AssistantTurn(None, (ToolCall("1", "add", '{"a":2,"b":3}'),))])
        store = InMemoryChatHistory()
        chat = RunnableWithMessageHistory(ToolAgent(model, self.registry), store)
        with self.assertRaises(StopIteration):
            chat.invoke({"session_id": "a", "question": "2+3?"})
        self.assertEqual(self.calls, [(2, 3)])
        self.assertEqual(store.get_messages("a"), [])

    def test_policy_receives_validated_immutable_defaults_and_allows_batch(self):
        def scaled(a: int, multiplier: int = 2) -> int:
            self.calls.append((a, multiplier))
            return a * multiplier

        seen = []

        def policy(requests):
            seen.extend(requests)
            with self.assertRaises(TypeError):
                requests[0].arguments["a"] = 999
            return all(request.arguments["a"] < 10 for request in requests)

        model = ScriptedModel([AssistantTurn(None, (ToolCall("1", "scaled", '{"a":3}'),)), AssistantTurn("6")])
        agent = ToolAgent(model, ToolRegistry([Tool(scaled)]), tool_policy=policy)
        self.assertEqual(agent.invoke("x"), "6")
        self.assertEqual((seen[0].id, seen[0].name, dict(seen[0].arguments)), ("1", "scaled", {"a": 3, "multiplier": 2}))
        self.assertEqual(self.calls, [(3, 2)])

    def test_policy_denial_or_invalid_result_runs_no_tools(self):
        calls = (ToolCall("1", "add", '{"a":1,"b":2}'), ToolCall("2", "add", '{"a":3,"b":4}'))
        for decision, error in [(False, ToolExecutionDenied), (None, TypeError), (1, TypeError)]:
            model = ScriptedModel([AssistantTurn(None, calls)])
            with self.subTest(decision=decision), self.assertRaises(error):
                ToolAgent(model, self.registry, tool_policy=lambda _: decision).invoke("x")
            self.assertEqual(self.calls, [])

    def test_policy_not_called_for_invalid_tool_batch(self):
        seen = []
        calls = (ToolCall("1", "add", '{"a":1,"b":2}'), ToolCall("2", "bad", "{}"))
        model = ScriptedModel([AssistantTurn(None, calls)])
        with self.assertRaises(ValueError):
            ToolAgent(model, self.registry, tool_policy=lambda batch: seen.append(batch) or True).invoke("x")
        self.assertEqual(seen, [])
        self.assertEqual(self.calls, [])


if __name__ == "__main__":
    unittest.main()
