import asyncio
import unittest

from smartlangchain import Embeddings, FewShotPromptTemplate, MMRExampleSelector, PromptTemplate, SimilarityExampleSelector


class ExampleEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text):
        return {"search": [1, 0], "chain": [0, 1], "find": [0.9, 0.1], "bad": [0, 0]}[text]


class SimilarityExampleSelectorTests(unittest.TestCase):
    def setUp(self):
        self.examples = [
            {"question": "chain", "answer": "compose", "tags": ["a"]},
            {"question": "search", "answer": "retrieve", "tags": ["b"]},
        ]
        self.selector = SimilarityExampleSelector(ExampleEmbeddings(), self.examples,
                                                  input_keys=("question",), k=2)

    def test_ranking_snapshots_and_threshold(self):
        self.examples[1]["tags"].append("changed")
        selected = self.selector.invoke({"question": "find"})
        self.assertEqual([item["answer"] for item in selected], ["retrieve", "compose"])
        selected[0]["tags"].append("changed")
        self.assertEqual(self.selector.invoke({"question": "find"})[0]["tags"], ["b"])
        selector = SimilarityExampleSelector(ExampleEmbeddings(), self.examples,
                                             input_keys=("question",), min_score=0.8)
        self.assertEqual(len(selector.invoke({"question": "find"})), 1)

    def test_add_batch_is_atomic_and_validates_inputs(self):
        with self.assertRaises(ValueError):
            self.selector.add_examples([{"question": "search", "answer": "ok"}, {"question": "bad"}])
        self.assertEqual(len(self.selector.invoke({"question": "find"})), 2)
        self.selector.add_examples([{"question": "search", "answer": "new"}])
        self.assertEqual([x["answer"] for x in self.selector.invoke({"question": "search"})],
                         ["retrieve", "new"])
        with self.assertRaises(KeyError):
            self.selector.invoke({})
        with self.assertRaises(TypeError):
            self.selector.invoke({"question": 1})
        with self.assertRaises(ValueError):
            SimilarityExampleSelector(ExampleEmbeddings(), [], input_keys=("question", "question"))

    def test_prompt_integration_sync_and_async(self):
        prompt = FewShotPromptTemplate(PromptTemplate("Q: {question} A: {answer}"),
                                     example_selector=self.selector, suffix="Q: {question}")
        expected = "Q: search A: retrieve\n\nQ: chain A: compose\n\nQ: find"
        self.assertEqual(prompt.invoke({"question": "find"}), expected)
        self.assertEqual(asyncio.run(prompt.ainvoke({"question": "find"})), expected)


class MMRExampleSelectorTests(unittest.TestCase):
    def test_diversity_prompt_and_addition(self):
        examples = [
            {"question": "search", "answer": "first"},
            {"question": "find", "answer": "similar"},
            {"question": "chain", "answer": "different"},
        ]
        selector = MMRExampleSelector(ExampleEmbeddings(), examples[:2], input_keys=("question",),
                                      k=2, fetch_k=3, lambda_mult=0.2)
        selector.add_examples(examples[2:])
        prompt = FewShotPromptTemplate(PromptTemplate("{answer}"), example_selector=selector)
        self.assertEqual(prompt.invoke({"question": "search"}), "first\n\ndifferent")
        self.assertEqual(asyncio.run(prompt.ainvoke({"question": "search"})), "first\n\ndifferent")

    def test_threshold_and_options(self):
        examples = [{"question": "search"}, {"question": "find"}, {"question": "chain"}]
        selector = MMRExampleSelector(ExampleEmbeddings(), examples, input_keys=("question",),
                                      k=2, fetch_k=3, lambda_mult=0, min_score=0.5)
        self.assertEqual([item["question"] for item in selector.invoke({"question": "search"})],
                         ["search", "find"])
        with self.assertRaises(ValueError):
            MMRExampleSelector(ExampleEmbeddings(), examples, input_keys=("question",), k=2, fetch_k=1)
        with self.assertRaises(ValueError):
            MMRExampleSelector(ExampleEmbeddings(), examples, input_keys=("question",), lambda_mult=1.1)


if __name__ == "__main__":
    unittest.main()
