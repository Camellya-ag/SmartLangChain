import asyncio
import threading
import unittest

from smartlangchain import (AssistantTurn, AsyncTool, Tool, ToolAgent, ToolCall,
                            ToolCallingModel, ToolRegistry)


class MixedModel(ToolCallingModel):
    def complete(self, messages, tools):
        if messages[-1]["role"] == "tool":
            return AssistantTurn(messages[-1]["content"])
        return AssistantTurn(None, (ToolCall("one", "sync_action", '{"value":1}'),
                                    ToolCall("two", "async_action", '{"values":[2,3]}')))


class NativeAsyncToolTest(unittest.IsolatedAsyncioTestCase):
    async def test_mixed_agent_uses_native_async_and_preserves_order(self):
        calls = []
        loop_thread = threading.get_ident()

        def sync_action(value: int):
            calls.append(("sync", value, threading.get_ident()))
            return value

        async def async_action(values: list[int]):
            calls.append(("async", list(values), threading.get_ident()))
            await asyncio.sleep(0)
            return sum(values)

        registry = ToolRegistry([Tool(sync_action), AsyncTool(async_action)])
        self.assertEqual(registry.schemas()[1]["function"]["parameters"]["properties"]["values"]["type"], "array")
        self.assertEqual(await ToolAgent(MixedModel(), registry, tool_policy=lambda _: True).ainvoke("q"), "5")
        self.assertEqual([call[:2] for call in calls], [("sync", 1), ("async", [2, 3])])
        self.assertNotEqual(calls[0][2], loop_thread)
        self.assertEqual(calls[1][2], loop_thread)
        with self.assertRaises(TypeError):
            registry.invoke({"name": "async_action", "arguments": {"values": [2]}})
        self.assertEqual(await registry.ainvoke({"name": "async_action", "arguments": {"values": [2]}}), 2)

    async def test_sync_agent_rejects_batch_before_any_tool_or_policy(self):
        calls = []
        def sync_action(value: int):
            calls.append(value)
        async def async_action(values: list[int]):
            calls.append(values)
        agent = ToolAgent(MixedModel(), ToolRegistry([Tool(sync_action), AsyncTool(async_action)]),
                          tool_policy=lambda batch: calls.append("policy") or True)
        with self.assertRaisesRegex(TypeError, "ainvoke"):
            agent.invoke("q")
        self.assertEqual(calls, [])

    async def test_cancellation_stops_async_tool_and_later_calls(self):
        started, closed = asyncio.Event(), asyncio.Event()
        calls = []
        async def async_action(values: list[int]):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                closed.set()
        def sync_action(value: int):
            calls.append(value)
        class Model(ToolCallingModel):
            def complete(self, messages, tools):
                return AssistantTurn(None, (ToolCall("one", "async_action", '{"values":[1]}'),
                                            ToolCall("two", "sync_action", '{"value":2}')))
        task = asyncio.create_task(ToolAgent(Model(), ToolRegistry([AsyncTool(async_action), Tool(sync_action)]),
                                             tool_error_handler=lambda request, error: "failed").ainvoke("q"))
        await asyncio.wait_for(started.wait(), 2)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(closed.is_set())
        self.assertEqual(calls, [])

    async def test_async_error_handler_and_validation(self):
        def sync_action(value: int):
            return value
        async def async_action(values: list[int]):
            raise ValueError("private")
        registry = ToolRegistry([Tool(sync_action), AsyncTool(async_action)])
        seen = []
        agent = ToolAgent(MixedModel(), registry,
                          tool_error_handler=lambda request, error: seen.append(request.arguments["values"]) or "failed")
        self.assertEqual(await agent.ainvoke("q"), "failed")
        self.assertEqual(seen, [(2, 3)])
        with self.assertRaises(TypeError):
            await registry.ainvoke({"name": "async_action", "arguments": {"values": [True]}})
        with self.assertRaises(TypeError):
            AsyncTool(sync_action)
        async def generator():
            yield 1
        with self.assertRaises(TypeError):
            Tool(generator)


if __name__ == "__main__":
    unittest.main()
