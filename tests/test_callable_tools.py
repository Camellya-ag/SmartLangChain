import asyncio
from functools import partial
import inspect
import unittest

from smartlangchain import AsyncTool, Tool, ToolRegistry


class CallableToolsTest(unittest.IsolatedAsyncioTestCase):
    async def test_callable_objects_and_partials_use_their_annotations(self):
        class SyncAction:
            def __call__(self, value: int, multiplier: int = 2):
                return value * multiplier

        class AsyncAction:
            async def __call__(self, value: int):
                await asyncio.sleep(0)
                return value + 1

        sync_tool = Tool(SyncAction(), name="sync_action")
        async_tool = AsyncTool(AsyncAction(), name="async_action")
        self.assertEqual(sync_tool.invoke({"value": 3}), 6)
        self.assertEqual(await async_tool.ainvoke({"value": 3}), 4)
        registry = ToolRegistry([sync_tool, async_tool])
        self.assertEqual(await registry.ainvoke({"name": "async_action", "arguments": {"value": 4}}), 5)
        with self.assertRaises(TypeError):
            Tool(AsyncAction(), name="wrong")
        bound = Tool(partial(SyncAction(), multiplier=3), name="bound")
        self.assertEqual(bound.invoke({"value": 2}), 6)
        self.assertEqual(bound.to_schema()["function"]["parameters"]["required"], ["value"])
        async_bound = AsyncTool(partial(AsyncAction(), value=9), name="async_bound")
        self.assertEqual(await async_bound.ainvoke({}), 10)
        with self.assertRaises(TypeError):
            Tool(partial(AsyncAction(), value=9), name="wrong_partial")

    async def test_deferred_results_are_rejected_and_owned_objects_closed(self):
        created = []
        async def pending():
            return 1
        def returns_coroutine(value: int):
            result = pending()
            created.append(result)
            return result
        with self.assertRaisesRegex(TypeError, "completed result"):
            Tool(returns_coroutine).invoke({"value": 1})
        self.assertEqual(inspect.getcoroutinestate(created[0]), inspect.CORO_CLOSED)

        def stream_values():
            yield 1
        def returns_generator(value: int):
            result = stream_values()
            created.append(result)
            return result
        with self.assertRaisesRegex(TypeError, "completed result"):
            Tool(returns_generator).invoke({"value": 1})
        self.assertEqual(inspect.getgeneratorstate(created[1]), inspect.GEN_CLOSED)

        async def nested(value: int):
            result = pending()
            created.append(result)
            return result
        with self.assertRaisesRegex(TypeError, "completed result"):
            await AsyncTool(nested).ainvoke({"value": 1})
        self.assertEqual(inspect.getcoroutinestate(created[2]), inspect.CORO_CLOSED)

    async def test_coroutine_callable_rejected_before_sync_execution(self):
        calls = []
        class AsyncAction:
            async def __call__(self, value: int):
                calls.append(value)
                return value
        with self.assertRaises(TypeError):
            Tool(AsyncAction(), name="action")
        self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()
