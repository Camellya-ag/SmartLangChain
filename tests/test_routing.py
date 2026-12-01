import asyncio
import unittest

from smartlangchain import (AsyncRunnableLambda, PromptTemplate, Runnable, RunnableAssign, RunnableBranch,
                            RunnableLambda, RunnablePassthrough)


class RoutingTest(unittest.TestCase):
    def test_branch_order_default_and_validation(self):
        checked = []
        branch = RunnableBranch([(lambda x: x < 0, lambda x: "negative"),
                                 (lambda x: checked.append(x) or x == 0, lambda x: "zero")],
                                default=lambda x: "positive")
        self.assertEqual(branch.invoke(-1), "negative")
        self.assertEqual(checked, [])
        self.assertEqual(branch.invoke(0), "zero")
        self.assertEqual(branch.invoke(1), "positive")
        with self.assertRaises(TypeError):
            RunnableBranch([(lambda _: 1, lambda _: "bad")], default=lambda _: "default").invoke(None)

    def test_assign_preserves_fields_and_rejects_collisions_before_execution(self):
        seen = []
        assign = RunnableAssign({"double": lambda data: seen.append(data["value"]) or data["value"] * 2})
        original = {"value": 2}
        self.assertEqual(assign.invoke(original), {"value": 2, "double": 4})
        self.assertEqual(original, {"value": 2})
        with self.assertRaises(ValueError):
            assign.invoke({"value": 2, "double": "existing"})
        self.assertEqual(seen, [2])
        with self.assertRaises(TypeError):
            assign.invoke("wrong")

    def test_passthrough_and_branch_preserve_stream_chunks_and_close(self):
        closed = []

        class Pieces(Runnable):
            def invoke(self, value):
                return "ab"

            def stream(self, value):
                try:
                    yield "a"
                    yield "b"
                finally:
                    closed.append(True)

        branch = RunnableBranch([(lambda value: value == "yes", Pieces())], default=lambda _: "no")
        chain = PromptTemplate("{answer}") | branch | RunnablePassthrough()
        self.assertEqual(list(chain.stream({"answer": "yes"})), ["a", "b"])
        self.assertEqual(list(chain.stream({"answer": "no"})), ["no"])
        iterator = chain.stream({"answer": "yes"})
        self.assertEqual(next(iterator), "a")
        iterator.close()
        self.assertEqual(closed, [True, True])
        self.assertIsNone(RunnablePassthrough().invoke(None))


class AsyncRoutingTest(unittest.IsolatedAsyncioTestCase):
    async def test_async_stream_routes_and_closes(self):
        closed = []

        class Pieces(Runnable):
            def invoke(self, value):
                return "complete"

            async def astream(self, value):
                try:
                    yield "a"
                    yield "b"
                finally:
                    closed.append(True)

        async def condition(value):
            return value == "yes"

        branch = RunnableBranch([(AsyncRunnableLambda(condition), Pieces())], default=lambda _: "no")
        stream = (branch | RunnablePassthrough()).astream("yes")
        self.assertEqual(await anext(stream), "a")
        await stream.aclose()
        self.assertEqual(closed, [True])
        self.assertEqual([chunk async for chunk in branch.astream("no")], ["no"])
        invalid = RunnableBranch([(lambda _: 1, Pieces())], default=lambda _: "no")
        with self.assertRaises(TypeError):
            _ = [chunk async for chunk in invalid.astream("yes")]

    async def test_async_branch_conditions_and_actions(self):
        async def condition(value):
            return value > 0

        async def action(value):
            return value * 2

        branch = RunnableBranch([(AsyncRunnableLambda(condition), AsyncRunnableLambda(action))], default=lambda _: 0)
        self.assertEqual(await branch.ainvoke(3), 6)
        self.assertEqual(await branch.ainvoke(-1), 0)

    async def test_async_assign_fields_run_concurrently(self):
        count = 0
        ready = asyncio.Event()

        async def compute(data):
            nonlocal count
            count += 1
            if count == 2:
                ready.set()
            await asyncio.wait_for(ready.wait(), timeout=1)
            return data["value"] * 2

        assign = RunnableAssign({"a": AsyncRunnableLambda(compute), "b": AsyncRunnableLambda(compute)})
        self.assertEqual(await assign.ainvoke({"value": 3}), {"value": 3, "a": 6, "b": 6})


if __name__ == "__main__":
    unittest.main()
