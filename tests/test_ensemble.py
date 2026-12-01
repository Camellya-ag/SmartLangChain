import asyncio
import unittest

from smartlangchain import (AsyncRunnableLambda, Document, EnsembleRetriever, FakeChatModel,
                            InMemoryRetriever, RetrievalQA, RunnableLambda)


class EnsembleTest(unittest.TestCase):
    def setUp(self):
        self.a = Document("A", {"source": "a", "start": 0})
        self.b = Document("B", {"source": "b", "start": 0})
        self.c = Document("C", {"source": "c", "start": 0})

    def test_weighted_fusion_dedup_and_qa(self):
        first = RunnableLambda(lambda _: [self.a, self.b, self.b])
        second = RunnableLambda(lambda _: [self.b, self.c, self.a])
        retriever = EnsembleRetriever([first, second], weights=[1, 2], k=3, rank_constant=0)
        result = retriever.invoke("q")
        self.assertEqual([doc.text for doc in result], ["B", "A", "C"])
        result[0].metadata["source"] = "mutated"
        self.assertEqual(self.b.metadata["source"], "b")
        qa = RetrievalQA(retriever, FakeChatModel("answer"))
        self.assertEqual(qa.invoke("q")["documents"][0].metadata["source"], "b")

    def test_default_and_custom_identity_and_ties(self):
        same_text = Document("A", {"source": "other", "start": 0})
        retriever = EnsembleRetriever([RunnableLambda(lambda _: [self.a, same_text])], k=4)
        self.assertEqual(len(retriever.invoke("q")), 2)
        collapsed = EnsembleRetriever([RunnableLambda(lambda _: [self.a, same_text])], k=4, key=lambda doc: doc.text)
        self.assertEqual(len(collapsed.invoke("q")), 1)
        tied = EnsembleRetriever([RunnableLambda(lambda _: [self.b]), RunnableLambda(lambda _: [self.a])], k=2)
        self.assertEqual([doc.text for doc in tied.invoke("q")], ["B", "A"])

    def test_row_identity_keeps_matching_rows_and_separates_other_rows(self):
        first = Document("same", {"source": "data.csv", "row": 1, "start": 0})
        second = Document("same", {"source": "data.csv", "row": 2, "start": 0})
        retriever = EnsembleRetriever([RunnableLambda(lambda _: [first, second]),
                                      RunnableLambda(lambda _: [second, first])], k=4)
        self.assertEqual([document.metadata["row"] for document in retriever.invoke("q")], [1, 2])
        ignored = EnsembleRetriever([RunnableLambda(lambda _: [Document("x", {"row": True}),
                                                               Document("x", {"row": "1"})])])
        self.assertEqual(len(ignored.invoke("q")), 1)

    def test_zero_weight_and_empty_results(self):
        def forbidden(_):
            raise AssertionError("zero-weight retriever must not run")

        retriever = EnsembleRetriever([RunnableLambda(forbidden), InMemoryRetriever([])], weights=[0, 1])
        self.assertEqual(retriever.invoke("hello"), [])

    def test_validation_and_bad_retriever(self):
        one = RunnableLambda(lambda _: [self.a])
        for weights in ([], [-1], [float("nan")], [0], [True]):
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                EnsembleRetriever([one], weights=weights)
        with self.assertRaises(ValueError):
            EnsembleRetriever([one], rank_constant=10 ** 400)
        with self.assertRaises(TypeError):
            EnsembleRetriever([RunnableLambda(lambda _: ["bad"])]).invoke("q")
        with self.assertRaises(TypeError):
            EnsembleRetriever([one], key=lambda _: []).invoke("q")


class AsyncEnsembleTest(unittest.IsolatedAsyncioTestCase):
    async def test_async_branches_and_fusion(self):
        started = 0
        ready = asyncio.Event()

        async def branch(query):
            nonlocal started
            started += 1
            if started == 2:
                ready.set()
            await asyncio.wait_for(ready.wait(), timeout=1)
            return [Document("same", {"source": "x"})]

        retriever = EnsembleRetriever([AsyncRunnableLambda(branch), AsyncRunnableLambda(branch)])
        result = await retriever.ainvoke("q")
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].text, "same")


if __name__ == "__main__":
    unittest.main()
