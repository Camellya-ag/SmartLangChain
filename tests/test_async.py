import asyncio
from functools import partial
import inspect
import threading
import unittest

from smartlangchain import (AsyncRunnableLambda, ChatPromptTemplate, InMemoryChatHistory, Message,
                            MessagesPlaceholder, PromptTemplate, RunnableLambda, RunnableParallel,
                            RunnableWithMessageHistory)


class AsyncTest(unittest.IsolatedAsyncioTestCase):
    async def test_async_callable_objects_are_explicit_and_composable(self):
        class AsyncAction:
            async def __call__(self, value, suffix="!"):
                return value + suffix

        action = AsyncAction()
        with self.assertRaises(TypeError):
            RunnableLambda(action)
        with self.assertRaises(TypeError):
            RunnableLambda(partial(action, suffix="?"))
        with self.assertRaises(TypeError):
            PromptTemplate("{text}") | action
        chain = PromptTemplate("{text}") | AsyncRunnableLambda(partial(action, suffix="?"))
        self.assertEqual(await chain.ainvoke({"text": "hello"}), "hello?")
        with self.assertRaises(TypeError):
            chain.invoke({"text": "hello"})

    async def test_unexpected_awaitables_are_closed_and_not_forwarded(self):
        created = []
        async def deferred(value):
            return value
        def bad_sync(value):
            coroutine = deferred(value)
            created.append(coroutine)
            return coroutine
        with self.assertRaisesRegex(TypeError, "awaitable"):
            (RunnableLambda(bad_sync) | str).invoke("q")
        self.assertEqual(inspect.getcoroutinestate(created[-1]), inspect.CORO_CLOSED)
        async def bad_async(value):
            coroutine = deferred(value)
            created.append(coroutine)
            return coroutine
        with self.assertRaisesRegex(TypeError, "awaitable"):
            await AsyncRunnableLambda(bad_async).ainvoke("q")
        self.assertEqual(inspect.getcoroutinestate(created[-1]), inspect.CORO_CLOSED)
        with self.assertRaises(TypeError):
            RunnableLambda(None)

    async def test_mixed_chain_and_sync_guard(self):
        async def model(prompt):
            await asyncio.sleep(0)
            return prompt.upper()

        chain = PromptTemplate("Hello {name}") | AsyncRunnableLambda(model) | str.lower
        self.assertEqual(await chain.ainvoke({"name": "Ada"}), "hello ada")
        with self.assertRaises(TypeError):
            chain.invoke({"name": "Ada"})
        with self.assertRaises(TypeError):
            RunnableLambda(model)

    async def test_parallel_async_branches_run_concurrently(self):
        entered = 0
        both_entered = asyncio.Event()

        async def branch(value):
            nonlocal entered
            entered += 1
            if entered == 2:
                both_entered.set()
            await asyncio.wait_for(both_entered.wait(), timeout=1)
            return value + 1

        runnable = RunnableParallel({"a": AsyncRunnableLambda(branch), "b": AsyncRunnableLambda(branch)})
        self.assertEqual(await runnable.ainvoke(1), {"a": 2, "b": 2})

    async def test_abatch_limits_concurrency_and_preserves_order(self):
        active = peak = 0

        async def work(value):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            try:
                await asyncio.sleep(0.01 * (4 - value))
                return value * 2
            finally:
                active -= 1

        self.assertEqual(await AsyncRunnableLambda(work).abatch([0, 1, 2, 3], max_concurrency=2), [0, 2, 4, 6])
        self.assertEqual(peak, 2)
        with self.assertRaises(ValueError):
            await AsyncRunnableLambda(work).abatch([], max_concurrency=True)

    async def test_failure_cancels_siblings(self):
        started = asyncio.Event()
        cancelled = asyncio.Event()

        async def wait(_):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

        async def fail(_):
            await started.wait()
            raise RuntimeError("failed")

        parallel = RunnableParallel({"wait": AsyncRunnableLambda(wait), "fail": AsyncRunnableLambda(fail)})
        with self.assertRaisesRegex(RuntimeError, "failed"):
            await parallel.ainvoke(None)
        self.assertTrue(cancelled.is_set())

    async def test_sync_implementation_runs_off_event_loop(self):
        event_loop_thread = threading.get_ident()
        runnable = RunnableLambda(lambda _: threading.get_ident())
        self.assertNotEqual(await runnable.ainvoke(None), event_loop_thread)

    async def test_async_history_with_native_async_chain(self):
        received = []

        async def model(messages):
            received.append(messages)
            return "回复 " + messages[-1].content

        prompt = ChatPromptTemplate([MessagesPlaceholder("history"), ("user", "{question}")])
        store = InMemoryChatHistory()
        conversation = RunnableWithMessageHistory(prompt | AsyncRunnableLambda(model), store, max_turns=1)
        self.assertEqual(await conversation.ainvoke({"session_id": "a", "question": "你好"}), "回复 你好")
        await conversation.ainvoke({"session_id": "a", "question": "继续"})
        self.assertEqual(received[-1], [Message("user", "你好"), Message("assistant", "回复 你好"),
                                         Message("user", "继续")])
        self.assertEqual(len(store.get_messages("a")), 4)

    async def test_async_history_cancelled_before_save(self):
        started = asyncio.Event()

        async def slow(_):
            started.set()
            await asyncio.Event().wait()

        store = InMemoryChatHistory()
        conversation = RunnableWithMessageHistory(AsyncRunnableLambda(slow), store)
        task = asyncio.create_task(conversation.ainvoke({"session_id": "a", "question": "hello"}))
        await started.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(store.get_messages("a"), [])


if __name__ == "__main__":
    unittest.main()
