import unittest

from smartlangchain import (AsyncRunnableLambda, Document, RetrievalEvaluator, RetrievalExample, RunnableLambda)


class EvaluationTest(unittest.TestCase):
    def test_metrics_duplicates_and_cutoff(self):
        results = {"q1": [Document("x", {"source": "x"}), Document("a", {"source": "a"}),
                          Document("again", {"source": "a"}), Document("b", {"source": "b"})],
                   "q2": []}
        evaluator = RetrievalEvaluator(RunnableLambda(lambda query: results[query]), k=3)
        report = evaluator.evaluate([RetrievalExample("q1", {"a", "b"}), RetrievalExample("q2", {"a"})])
        first, second = report.cases
        self.assertEqual(first.retrieved_ids, ("x", "a", "a"))
        self.assertAlmostEqual(first.precision, 1 / 3)
        self.assertEqual(first.recall, 0.5)
        self.assertEqual(first.reciprocal_rank, 0.5)
        self.assertTrue(first.hit)
        self.assertFalse(second.hit)
        self.assertAlmostEqual(report.precision, 1 / 6)
        self.assertEqual(report.recall, 0.25)
        self.assertEqual(report.mean_reciprocal_rank, 0.25)
        self.assertEqual(report.hit_rate, 0.5)

    def test_custom_ids_and_less_than_k(self):
        retriever = RunnableLambda(lambda _: [Document("text", {"id": "a"})])
        report = RetrievalEvaluator(retriever, k=4, document_id=lambda doc: doc.metadata["id"]).evaluate(
            [RetrievalExample("q", ["a"])])
        self.assertEqual(report.precision, 0.25)
        self.assertEqual(report.recall, 1.0)

    def test_invalid_dataset_and_results_fail_explicitly(self):
        with self.assertRaises(ValueError):
            RetrievalExample("q", set())
        with self.assertRaises(TypeError):
            RetrievalExample("q", "abc")
        with self.assertRaises(ValueError):
            RetrievalEvaluator(RunnableLambda(lambda _: []), k=0)
        evaluator = RetrievalEvaluator(RunnableLambda(lambda _: [Document("no source")]))
        with self.assertRaises(ValueError):
            evaluator.evaluate([])
        with self.assertRaises(KeyError):
            evaluator.evaluate([RetrievalExample("q", {"a"})])
        with self.assertRaises(TypeError):
            RetrievalEvaluator(RunnableLambda(lambda _: ["not a document"])).evaluate([RetrievalExample("q", {"a"})])


class AsyncEvaluationTest(unittest.IsolatedAsyncioTestCase):
    async def test_async_retriever(self):
        async def retrieve(query):
            return [Document(query, {"source": query})]

        report = await RetrievalEvaluator(AsyncRunnableLambda(retrieve), k=1).aevaluate(
            [RetrievalExample("a", {"a"}), RetrievalExample("b", {"a"})])
        self.assertEqual(report.hit_rate, 0.5)
        self.assertEqual(report.mean_reciprocal_rank, 0.5)


if __name__ == "__main__":
    unittest.main()
