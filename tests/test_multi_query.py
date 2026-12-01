import asyncio
import unittest

from smartlangchain import (AsyncRunnableLambda, Document, FakeChatModel, MultiQueryRetriever,
                            RetrievalQA, RunnableLambda)


class MultiQueryTest(unittest.IsolatedAsyncioTestCase):
    async def test_interleaves_deduplicates_and_composes(self):
        calls = []
        shared = Document("common", {"source": "shared", "nested": [1]})
        documents = {"q": [shared, Document("first")], "alternate": [shared, Document("second")],
                     "other": [Document("third")]}

        def search(query):
            calls.append(query)
            return documents[query]

        multi = MultiQueryRetriever(search, lambda _: [" q ", "alternate", "alternate", "other", "skipped"],
                                    max_queries=3, k=4)
        result = multi.invoke(" q ")
        self.assertEqual(calls, ["q", "alternate", "other"])
        self.assertEqual([doc.text for doc in result], ["common", "third", "first", "second"])
        result[0].metadata["nested"].append(2)
        self.assertEqual(shared.metadata["nested"], [1])
        qa = RetrievalQA(multi, FakeChatModel("answer"))
        self.assertEqual(len(qa.invoke("q")["documents"]), 4)
        self.assertEqual([doc.text for doc in await multi.ainvoke("q")], ["common", "third", "first", "second"])

    async def test_validation_empty_and_custom_identity(self):
        calls = []
        retrieve = RunnableLambda(lambda query: calls.append(query) or [Document("x", {"source": query})])
        for invalid in ("text", ["valid", " "], [1]):
            with self.subTest(invalid=invalid), self.assertRaises(TypeError):
                MultiQueryRetriever(retrieve, lambda _: invalid).invoke("q")
        self.assertEqual(calls, [])
        self.assertEqual(MultiQueryRetriever(retrieve, lambda _: [], include_original=False).invoke("q"), [])
        collapsed = MultiQueryRetriever(retrieve, lambda _: ["a", "b"], include_original=False, key=lambda doc: doc.text)
        self.assertEqual(len(collapsed.invoke("q")), 1)
        with self.assertRaises(TypeError):
            MultiQueryRetriever(retrieve, lambda _: [], key=lambda doc: []).invoke("q")
        with self.assertRaises(TypeError):
            MultiQueryRetriever(lambda _: ["bad"], lambda _: []).invoke("q")
        for options in ({"max_queries": 0}, {"k": True}, {"include_original": 1}):
            with self.subTest(options=options), self.assertRaises((ValueError, TypeError)):
                MultiQueryRetriever(retrieve, lambda _: [], **options)

    async def test_async_queries_concurrent_and_siblings_cancelled_on_failure(self):
        started, cancelled = asyncio.Event(), asyncio.Event()
        async def generate(question):
            return ["other"]
        async def search(query):
            if query == "other":
                await started.wait()
                raise RuntimeError("failed")
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()
        retriever = MultiQueryRetriever(AsyncRunnableLambda(search), AsyncRunnableLambda(generate))
        with self.assertRaisesRegex(RuntimeError, "failed"):
            await asyncio.wait_for(retriever.ainvoke("q"), 2)
        self.assertTrue(cancelled.is_set())


if __name__ == "__main__":
    unittest.main()
