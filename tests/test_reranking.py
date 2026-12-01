import asyncio
import unittest

from smartlangchain import (AsyncRunnableLambda, Document, FakeChatModel, RerankingRetriever,
                            RetrievalQA, RunnableLambda)


class RerankingTest(unittest.IsolatedAsyncioTestCase):
    async def test_scored_results_use_one_pass_and_keep_document_snapshots(self):
        docs = [Document("low", {"score": 1}), Document("high", {"score": 3, "nested": [1]}),
                Document("tie", {"score": 3})]
        calls = []
        def score(item):
            calls.append(item["document"].text)
            return item["document"].metadata["score"]
        reranker = RerankingRetriever(lambda _: docs, score, k=2, min_score=2)
        result = reranker.invoke_with_scores("q")
        self.assertEqual([(doc.text, value) for doc, value in result], [("high", 3.0), ("tie", 3.0)])
        self.assertEqual(calls, ["low", "high", "tie"])
        result[0][0].metadata["nested"].append(2)
        self.assertEqual(docs[1].metadata["nested"], [1])
        calls.clear()
        async_result = await reranker.ainvoke_with_scores("q")
        self.assertEqual([(doc.text, value) for doc, value in async_result], [("high", 3.0), ("tie", 3.0)])
        self.assertCountEqual(calls, ["low", "high", "tie"])
        self.assertEqual(await RerankingRetriever(lambda _: [], score).ainvoke_with_scores("q"), [])

    async def test_ranking_threshold_and_isolation(self):
        docs = [Document("low", {"score": 1, "nested": [1]}),
                Document("high", {"score": 3}), Document("tie", {"score": 3})]
        def score(item):
            self.assertEqual(item["query"], "question")
            value = item["document"].metadata["score"]
            item["document"].text = "modified"
            return value
        reranker = RerankingRetriever(lambda _: docs, score, k=2, min_score=2)
        result = reranker.invoke("question")
        self.assertEqual([doc.text for doc in result], ["high", "tie"])
        self.assertEqual([doc.text for doc in await reranker.ainvoke("question")], ["high", "tie"])
        result[0].metadata["score"] = 99
        self.assertEqual(docs[1].metadata["score"], 3)
        qa = RetrievalQA(reranker, FakeChatModel("answer"))
        self.assertEqual([doc.text for doc in qa.invoke("question")["documents"]], ["high", "tie"])

    async def test_async_concurrency_and_failure_cancellation(self):
        active, peak = 0, 0
        both = asyncio.Event()
        async def score(item):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            if active == 2:
                both.set()
            try:
                await asyncio.wait_for(both.wait(), 2)
                return int(item["document"].text)
            finally:
                active -= 1
        docs = [Document("1"), Document("3"), Document("2")]
        reranker = RerankingRetriever(lambda _: docs, AsyncRunnableLambda(score), k=3, max_concurrency=2)
        self.assertEqual([doc.text for doc in await reranker.ainvoke("q")], ["3", "2", "1"])
        self.assertEqual(peak, 2)

        started, cancelled = asyncio.Event(), asyncio.Event()
        async def fail(item):
            if item["document"].text == "3":
                await started.wait()
                raise RuntimeError("failed")
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()
        failing = RerankingRetriever(lambda _: docs[:2], AsyncRunnableLambda(fail), max_concurrency=2)
        with self.assertRaisesRegex(RuntimeError, "failed"):
            await asyncio.wait_for(failing.ainvoke("q"), 2)
        self.assertTrue(cancelled.is_set())

    async def test_invalid_scores_and_empty_results(self):
        def forbidden(value):
            raise AssertionError("empty results must not be scored")
        self.assertEqual(RerankingRetriever(lambda _: [], forbidden).invoke("q"), [])
        for invalid in (True, None, float("nan"), float("inf"), 10**400):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                RerankingRetriever(lambda _: [Document("x")], lambda _: invalid).invoke("q")
        with self.assertRaises(ValueError):
            RerankingRetriever(lambda _: [], forbidden, min_score=float("nan"))
        with self.assertRaises(TypeError):
            RerankingRetriever(lambda _: ["bad"], forbidden).invoke("q")
        with self.assertRaises(ValueError):
            RerankingRetriever(lambda _: [], forbidden, max_concurrency=0)


if __name__ == "__main__":
    unittest.main()
