import asyncio
import threading
import unittest

from smartlangchain import (AssistantTurn, InMemoryChatHistory, RunnableWithMessageHistory, Tool,
                            ToolAgent, ToolCall, ToolCallingModel, ToolExecutionDenied, ToolRegistry)


class AsyncAgentTest(unittest.IsolatedAsyncioTestCase):
    async def test_cancel_during_model_does_not_start_tools(self):
        started, release, finished = threading.Event(), threading.Event(), threading.Event()
        calls = []

        def action(value: int) -> int:
            calls.append(value)
            return value

        class BlockingModel(ToolCallingModel):
            def complete(self, messages, tools):
                started.set()
                release.wait(3)
                finished.set()
                return AssistantTurn(None, (ToolCall("one", "action", '{"value":1}'),))

        store = InMemoryChatHistory()
        chat = RunnableWithMessageHistory(ToolAgent(BlockingModel(), ToolRegistry([Tool(action)])), store)
        task = asyncio.create_task(chat.ainvoke({"session_id": "a", "question": "go"}))
        try:
            self.assertTrue(await asyncio.to_thread(started.wait, 2))
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        finally:
            release.set()
        self.assertTrue(await asyncio.to_thread(finished.wait, 2))
        self.assertEqual(calls, [])
        self.assertEqual(store.get_messages("a"), [])

    async def test_cancel_during_tool_does_not_start_later_tool(self):
        started, release, finished = threading.Event(), threading.Event(), threading.Event()
        calls = []

        def action(value: int) -> int:
            if value == 1:
                started.set()
                release.wait(3)
                calls.append(value)
                finished.set()
            else:
                calls.append(value)
            return value

        class Model(ToolCallingModel):
            def complete(self, messages, tools):
                return AssistantTurn(None, (ToolCall("one", "action", '{"value":1}'),
                                            ToolCall("two", "action", '{"value":2}')))

        task = asyncio.create_task(ToolAgent(Model(), ToolRegistry([Tool(action)])).ainvoke("go"))
        try:
            self.assertTrue(await asyncio.to_thread(started.wait, 2))
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        finally:
            release.set()
        self.assertTrue(await asyncio.to_thread(finished.wait, 2))
        self.assertEqual(calls, [1])

    async def test_native_async_model_and_policy(self):
        calls = []

        def add(a: int, b: int) -> int:
            calls.append((a, b))
            return a + b

        class NativeModel(ToolCallingModel):
            def complete(self, messages, tools):
                raise AssertionError("synchronous model should not run")

            async def acomplete(self, messages, tools):
                if messages[-1]["role"] == "tool":
                    return AssistantTurn(messages[-1]["content"])
                return AssistantTurn(None, (ToolCall("one", "add", '{"a":2,"b":3}'),))

        agent = ToolAgent(NativeModel(), ToolRegistry([Tool(add)]), tool_policy=lambda _: True)
        self.assertEqual(await agent.ainvoke("q"), "5")
        self.assertEqual(calls, [(2, 3)])
        denied = ToolAgent(NativeModel(), ToolRegistry([Tool(add)]), tool_policy=lambda _: False)
        with self.assertRaises(ToolExecutionDenied):
            await denied.ainvoke("q")
        self.assertEqual(calls, [(2, 3)])

    async def test_cancel_during_policy_does_not_start_tools(self):
        started, release, finished = threading.Event(), threading.Event(), threading.Event()
        calls = []

        def action(value: int) -> int:
            calls.append(value)
            return value

        def policy(_):
            started.set()
            release.wait(3)
            finished.set()
            return True

        class Model(ToolCallingModel):
            def complete(self, messages, tools):
                return AssistantTurn(None, (ToolCall("one", "action", '{"value":1}'),))

        task = asyncio.create_task(ToolAgent(Model(), ToolRegistry([Tool(action)]), tool_policy=policy).ainvoke("go"))
        try:
            self.assertTrue(await asyncio.to_thread(started.wait, 2))
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        finally:
            release.set()
        self.assertTrue(await asyncio.to_thread(finished.wait, 2))
        self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()
