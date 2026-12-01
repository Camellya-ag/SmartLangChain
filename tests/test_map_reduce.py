import asyncio
import unittest

from smartlangchain import AsyncRunnableLambda, Document, MapReduceDocuments, Runnable, RunnableLambda


class MapReduceTest(unittest.IsolatedAsyncioTestCase):
    async def test_sync_composition_order_and_empty(self):
        chain = MapReduceDocuments(lambda doc: doc.text.upper(), lambda values: "|".join(values))
        docs = [Document("one"), Document("two")]
        self.assertEqual(chain.invoke(docs), "ONE|TWO")
        self.assertEqual(chain.invoke([]), "")
        self.assertEqual((chain | RunnableLambda(len)).invoke(docs), 7)
        for invalid in ("bad", [Document("ok"), "bad"], [Document(3)]):
            with self.subTest(invalid=invalid), self.assertRaises(TypeError):
                chain.invoke(invalid)
        with self.assertRaises(ValueError):
            MapReduceDocuments(lambda doc: doc, lambda values: values, max_concurrency=True)

    async def test_async_limits_concurrency_preserves_order(self):
        active, peak = 0, 0
        both_started = asyncio.Event()

        async def mapper(doc):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            if active == 2:
                both_started.set()
            try:
                await asyncio.wait_for(both_started.wait(), 2)
                if doc.text == "first":
                    await asyncio.sleep(0.01)
                return doc.text.upper()
            finally:
                active -= 1

        chain = MapReduceDocuments(AsyncRunnableLambda(mapper), lambda values: values, max_concurrency=2)
        self.assertEqual(await chain.ainvoke([Document("first"), Document("second"), Document("third")]),
                         ["FIRST", "SECOND", "THIRD"])
        self.assertEqual(peak, 2)

    async def test_failure_cancels_sibling_and_skips_reduce(self):
        started, cancelled = asyncio.Event(), asyncio.Event()
        reduced = []

        async def mapper(doc):
            if doc.text == "fail":
                await started.wait()
                raise RuntimeError("failed")
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

        chain = MapReduceDocuments(AsyncRunnableLambda(mapper), lambda values: reduced.append(values), max_concurrency=2)
        with self.assertRaisesRegex(RuntimeError, "failed"):
            await asyncio.wait_for(chain.ainvoke([Document("wait"), Document("fail")]), 2)
        self.assertTrue(cancelled.is_set())
        self.assertEqual(reduced, [])

    async def test_stream_reducer_receives_complete_map_and_closes(self):
        closed = []
        class Reducer(Runnable):
            def invoke(self, value):
                return "".join(value)

            def stream(self, value):
                try:
                    yield from value
                finally:
                    closed.append(True)

        chain = MapReduceDocuments(lambda doc: doc.text, Reducer())
        iterator = chain.stream([Document("one"), Document("two")])
        self.assertEqual(next(iterator), "one")
        iterator.close()
        self.assertEqual(closed, [True])

    async def test_async_stream_maps_in_order_and_closes_reducer(self):
        closed = []
        received = []

        async def mapper(document):
            if document.text == "first":
                await asyncio.sleep(0.01)
            return document.text.upper()

        class Reducer(Runnable):
            def invoke(self, value):
                raise NotImplementedError

            async def astream(self, value):
                received.append(value)
                try:
                    for item in value:
                        yield item
                finally:
                    closed.append(True)

        chain = MapReduceDocuments(AsyncRunnableLambda(mapper), Reducer(), max_concurrency=2)
        stream = chain.astream([Document("first"), Document("second")])
        self.assertEqual(await anext(stream), "FIRST")
        self.assertEqual(received, [["FIRST", "SECOND"]])
        await stream.aclose()
        self.assertEqual(closed, [True])
        self.assertEqual([item async for item in chain.astream([])], [])
        self.assertEqual(received[-1], [])

    async def test_async_stream_mapping_failure_skips_reducer(self):
        started, cancelled = asyncio.Event(), asyncio.Event()
        reduced = []

        async def mapper(document):
            if document.text == "fail":
                await started.wait()
                raise ValueError("mapping failed")
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

        chain = MapReduceDocuments(AsyncRunnableLambda(mapper), lambda values: reduced.append(values),
                                   max_concurrency=2)
        with self.assertRaisesRegex(ValueError, "mapping failed"):
            _ = [item async for item in chain.astream([Document("wait"), Document("fail")])]
        self.assertTrue(cancelled.is_set())
        self.assertEqual(reduced, [])


if __name__ == "__main__":
    unittest.main()
