import unittest

from smartlangchain import Document, InMemoryRetriever


class LexicalRetrieverTest(unittest.TestCase):
    def test_index_and_results_are_snapshots(self):
        source = Document("检索文档", {"nested": {"version": 1}})
        retriever = InMemoryRetriever([source])
        source.text = "不同内容"
        source.metadata["nested"]["version"] = 2
        result = retriever.invoke("检索")[0]
        self.assertEqual((result.text, result.metadata["nested"]["version"]), ("检索文档", 1))
        result.text = "修改后"
        result.metadata["nested"]["version"] = 3
        retriever.documents[0].text = "外部属性修改"
        retriever.vectors[0].clear()
        self.assertEqual(retriever.invoke("检索")[0], Document("检索文档", {"nested": {"version": 1}}))
        self.assertEqual(retriever.invoke("不同内容"), [])

    def test_add_batch_and_failure_are_consistent(self):
        retriever = InMemoryRetriever([Document("苹果")], k=2)
        retriever.add_documents([Document("香蕉"), Document("苹果香蕉")])
        self.assertEqual([doc.text for doc in retriever.invoke("香蕉")], ["香蕉", "苹果香蕉"])
        with self.assertRaises(TypeError):
            retriever.add_documents([Document("橙子"), Document(123)])
        self.assertEqual(retriever.invoke("橙子"), [])
        self.assertEqual(len(retriever.documents), 3)
        retriever.k = 1
        self.assertEqual(len(retriever.invoke("香蕉")), 1)

    def test_validation_and_empty_index(self):
        for bad in (0, -1, True, 1.5):
            with self.subTest(k=bad), self.assertRaises(ValueError):
                InMemoryRetriever([], k=bad)
        retriever = InMemoryRetriever([])
        with self.assertRaises(ValueError):
            retriever.k = False
        with self.assertRaises(TypeError):
            retriever.invoke(None)
        with self.assertRaises(TypeError):
            retriever.add_documents(["not a document"])
        self.assertEqual(retriever.invoke("hello"), [])


if __name__ == "__main__":
    unittest.main()
