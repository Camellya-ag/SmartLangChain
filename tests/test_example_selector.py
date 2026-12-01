import asyncio
import unittest

from smartlangchain import Embeddings, FewShotPromptTemplate, PromptTemplate, SimilarityExampleSelector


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


if __name__ == "__main__":
    unittest.main()
