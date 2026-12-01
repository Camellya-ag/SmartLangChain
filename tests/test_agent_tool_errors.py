import unittest
from copy import deepcopy

from smartlangchain import (AssistantTurn, Tool, ToolAgent, ToolCall, ToolCallingModel,
                            ToolExecutionDenied, ToolRegistry)


class ScriptedModel(ToolCallingModel):
    def __init__(self, calls):
        self.calls = calls
        self.requests = []

    def complete(self, messages, tools):
        self.requests.append(deepcopy(messages))
        return AssistantTurn(None, self.calls) if len(self.requests) == 1 else AssistantTurn("completed")


class ToolErrorTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.ran = []

        def calculate(value: int, factor: int = 2):
            self.ran.append(value)
            if value == 1:
                raise RuntimeError("secret details")
            return value * factor

        self.registry = ToolRegistry([Tool(calculate)])
        self.calls = (ToolCall("first", "calculate", '{"value":1}'),
                      ToolCall("second", "calculate", '{"value":2}'))

    async def test_opt_in_error_recovery_sync_and_async(self):
        for asynchronous in (False, True):
            model = ScriptedModel(self.calls)
            observed = []

            def handler(request, error):
                observed.append((request.id, dict(request.arguments), type(error)))
                with self.assertRaises(TypeError):
                    request.arguments["value"] = 9
                return "计算暂不可用"

            agent = ToolAgent(model, self.registry, tool_error_handler=handler)
            self.assertEqual(await agent.ainvoke("q") if asynchronous else agent.invoke("q"), "completed")
            self.assertEqual(observed, [("first", {"value": 1, "factor": 2}, RuntimeError)])
            self.assertEqual([(item["tool_call_id"], item["content"]) for item in model.requests[1][-2:]],
                             [("first", "计算暂不可用"), ("second", "4")])
            self.assertNotIn("secret details", str(model.requests[1]))

    async def test_default_and_handler_failure_stop_later_calls(self):
        for handler, error in ((None, RuntimeError), (lambda request, exc: None, TypeError),
                               (lambda request, exc: (_ for _ in ()).throw(ValueError("handler")), ValueError)):
            self.ran.clear()
            with self.subTest(handler=handler), self.assertRaises(error):
                ToolAgent(ScriptedModel(self.calls), self.registry, tool_error_handler=handler).invoke("q")
            self.assertEqual(self.ran, [1])

    async def test_invalid_calls_and_policy_denial_bypass_handler(self):
        handled = []
        handler = lambda request, error: handled.append(error) or "error"
        with self.assertRaises(ValueError):
            ToolAgent(ScriptedModel((ToolCall("x", "missing", "{}"),)), self.registry,
                      tool_error_handler=handler).invoke("q")
        with self.assertRaises(ToolExecutionDenied):
            ToolAgent(ScriptedModel(self.calls), self.registry, tool_policy=lambda calls: False,
                      tool_error_handler=handler).invoke("q")
        self.assertEqual(handled, [])
        self.assertEqual(self.ran, [])


if __name__ == "__main__":
    unittest.main()
