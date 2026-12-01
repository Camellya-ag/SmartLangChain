import asyncio
import unittest
import warnings

from smartlangchain import (AsyncRunnableLambda, InMemoryChatHistory, Message, Runnable,
                            RunnableLambda, RunnableWithMessageHistory, StringOutputParser, TracedRunnable)


class TwoChunks(Runnable):
    def invoke(self, value):
        return "ab"

    def stream(self, value):
        yield "a"
        yield "b"


class TraceTest(unittest.TestCase):
    def test_invoke_success_error_and_no_data(self):
        events = []
        step = TracedRunnable(RunnableLambda(lambda text: text.upper()), events.append, name="upper")
        self.assertEqual(step.invoke("secret"), "SECRET")
        self.assertEqual([event.phase for event in events], ["start", "end"])
        self.assertEqual(events[0].run_id, events[1].run_id)
        self.assertIsNone(events[0].elapsed_seconds)
        self.assertGreaterEqual(events[1].elapsed_seconds, 0)
        self.assertNotIn("secret", repr(events).lower())
        events.clear()

        def fail(_):
            raise ValueError("secret")

        with self.assertRaises(ValueError):
            TracedRunnable(RunnableLambda(fail), events.append, name="failure").invoke(None)
        self.assertEqual(events[-1].phase, "error")
        self.assertEqual(events[-1].error_type, "ValueError")
        self.assertNotIn("secret", repr(events))

    def test_stream_keeps_chunks_and_close_does_not_save_history(self):
        events = []
        store = InMemoryChatHistory()
        conversation = RunnableWithMessageHistory(TwoChunks(), store)
        traced = TracedRunnable(conversation, events.append, name="chat")
        iterator = traced.stream({"session_id": "a", "question": "hi"})
        self.assertEqual(next(iterator), "a")
        iterator.close()
        self.assertEqual([event.phase for event in events], ["start", "cancelled"])
        self.assertEqual(store.get_messages("a"), [])
        events.clear()
        parser = TracedRunnable(StringOutputParser(), events.append, name="parser")
        self.assertEqual(list((TwoChunks() | parser).stream(None)), ["a", "b"])
        self.assertEqual([(e.operation, e.phase) for e in events], [("transform", "start"), ("transform", "end")])
        self.assertEqual(list(traced.stream({"session_id": "a", "question": "hi"})), ["a", "b"])
        self.assertEqual(store.get_messages("a"), [Message("user", "hi"), Message("assistant", "ab")])

    def test_observer_failure_does_not_change_result(self):
        def broken(_):
            raise RuntimeError("sensitive info")

        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            self.assertEqual(TracedRunnable(RunnableLambda(lambda x: x), broken, name="id").invoke(7), 7)
        self.assertEqual(len(captured), 2)
        self.assertNotIn("sensitive", str(captured[0].message))

    def test_stream_error_is_reported_after_partial_output(self):
        class BrokenStream(Runnable):
            def invoke(self, value):
                raise RuntimeError("hidden")

            def stream(self, value):
                yield "part"
                raise RuntimeError("hidden")

        events = []
        stream = TracedRunnable(BrokenStream(), events.append, name="broken").stream(None)
        self.assertEqual(next(stream), "part")
        with self.assertRaises(RuntimeError):
            next(stream)
        self.assertEqual([event.phase for event in events], ["start", "error"])
        self.assertEqual(events[-1].error_type, "RuntimeError")
        self.assertNotIn("hidden", repr(events))


class AsyncTraceTest(unittest.IsolatedAsyncioTestCase):
    async def test_async_stream_and_transform_trace_lifecycle(self):
        events = []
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

        source = TracedRunnable(Pieces(), events.append, name="source")
        parser = TracedRunnable(StringOutputParser(), events.append, name="parser")
        self.assertEqual([chunk async for chunk in (source | parser).astream(None)], ["a", "b"])
        self.assertEqual([(e.operation, e.phase) for e in events],
                         [("atransform", "start"), ("astream", "start"),
                          ("astream", "end"), ("atransform", "end")])
        events.clear()
        stream = (source | parser).astream(None)
        self.assertEqual(await anext(stream), "a")
        await stream.aclose()
        self.assertEqual([(e.operation, e.phase) for e in events[-2:]],
                         [("astream", "cancelled"), ("atransform", "cancelled")])
        self.assertEqual(closed, [True, True])

    async def test_async_stream_error_and_task_cancellation(self):
        events = []
        started = asyncio.Event()
        closed = asyncio.Event()

        class Waiting(Runnable):
            def invoke(self, value):
                raise NotImplementedError

            async def astream(self, value):
                try:
                    if value == "error":
                        raise ValueError("secret")
                    started.set()
                    await asyncio.Event().wait()
                    yield value
                finally:
                    closed.set()

        traced = TracedRunnable(Waiting(), events.append, name="wait")
        with self.assertRaises(ValueError):
            _ = [chunk async for chunk in traced.astream("error")]
        self.assertEqual((events[-1].phase, events[-1].error_type), ("error", "ValueError"))
        self.assertNotIn("secret", repr(events))
        events.clear()
        closed.clear()
        task = asyncio.create_task(anext(traced.astream("wait")))
        await started.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(closed.is_set())
        self.assertEqual([event.phase for event in events], ["start", "cancelled"])

    async def test_async_success_and_cancellation(self):
        events = []
        started = asyncio.Event()

        async def wait(value):
            started.set()
            await asyncio.Event().wait()

        traced = TracedRunnable(AsyncRunnableLambda(wait), events.append, name="wait")
        task = asyncio.create_task(traced.ainvoke("x"))
        await started.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual([event.phase for event in events], ["start", "cancelled"])
        events.clear()

        async def double(value):
            return value * 2

        self.assertEqual(await TracedRunnable(AsyncRunnableLambda(double), events.append, name="double").ainvoke(2), 4)
        self.assertEqual([(e.operation, e.phase) for e in events], [("ainvoke", "start"), ("ainvoke", "end")])


if __name__ == "__main__":
    unittest.main()
