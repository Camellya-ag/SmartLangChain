import io
import json
import unittest
from copy import deepcopy
from unittest.mock import patch

from smartlangchain import (AssistantTurn, OpenAICompatibleToolModel, Tool, ToolAgent,
                            ToolCall, ToolCallingModel, ToolRegistry)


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


if __name__ == "__main__":
    unittest.main()
