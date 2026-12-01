import unittest

from smartlangchain import (AsyncRunnableLambda, Document, FakeChatModel, InMemoryRetriever,
                            PromptTemplate, RetrievalQA, RunnableLambda)


class RetrievalQATest(unittest.TestCase):
    def test_grounded_answer_and_sources(self):
        docs = [Document("检索器查找文档", {"source": "guide.md", "start": 4}), Document("模板组合提示")]
        seen = []
        model = FakeChatModel(lambda prompt: seen.append(prompt) or "检索器用于查找文档 [1]。")
        chain = RetrievalQA(InMemoryRetriever(docs, k=1), model)
        result = chain.invoke("检索器有什么作用？")
        self.assertEqual(result["answer"], "检索器用于查找文档 [1]。")
        self.assertEqual(result["documents"][0].metadata, {"source": "guide.md", "start": 4})
        self.assertIn("[1] 检索器查找文档", seen[0])
        self.assertIn("检索器有什么作用？", seen[0])

    def test_empty_results_skip_prompt_and_model(self):
        def forbidden(_):
            raise AssertionError("must not be called")

        chain = RetrievalQA(InMemoryRetriever([]), RunnableLambda(forbidden), prompt=RunnableLambda(forbidden))
        self.assertEqual(chain.invoke("hello"), {"answer": "没有找到相关资料，无法回答。", "documents": []})
        with self.assertRaises(ValueError):
            chain.invoke(" ")

    def test_custom_prompt_and_invalid_components(self):
        retriever = RunnableLambda(lambda _: [Document("context")])
        chain = RetrievalQA(retriever, FakeChatModel(lambda prompt: prompt),
                            prompt=PromptTemplate("{question}|{context}"))
        self.assertEqual(chain.invoke("q")["answer"], "q|[1] context")
        with self.assertRaises(TypeError):
            RetrievalQA(RunnableLambda(lambda _: ["bad"]), FakeChatModel("ok")).invoke("q")
        with self.assertRaises(TypeError):
            RetrievalQA(retriever, RunnableLambda(lambda _: None)).invoke("q")


class AsyncRetrievalQATest(unittest.IsolatedAsyncioTestCase):
    async def test_native_async_retriever_and_model(self):
        async def retrieve(question):
            return [Document("上下文", {"source": question})]

        async def model(prompt):
            return "异步回答"

        chain = RetrievalQA(AsyncRunnableLambda(retrieve), AsyncRunnableLambda(model))
        result = await chain.ainvoke("问题")
        self.assertEqual(result["answer"], "异步回答")
        self.assertEqual(result["documents"][0].metadata["source"], "问题")


if __name__ == "__main__":
    unittest.main()
