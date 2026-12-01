import unittest

from smartlangchain import (AsyncRunnableLambda, ConversationalRetrievalQA, Document, FakeChatModel,
                            InMemoryChatHistory, InMemoryRetriever, Message, RetrievalQA, RunnableLambda,
                            RunnableWithMessageHistory)


class ConversationalQATest(unittest.TestCase):
    def setUp(self):
        documents = [Document("检索器查找相关文档", {"source": "retrieval.md"})]
        qa = RetrievalQA(InMemoryRetriever(documents, k=1), FakeChatModel("它查找相关文档 [1]。"))
        self.rewrites = []

        def rewrite(inputs):
            self.rewrites.append(inputs)
            return "检索器的作用是什么？"

        self.store = InMemoryChatHistory()
        self.chat = RunnableWithMessageHistory(ConversationalRetrievalQA(qa, question_rewriter=RunnableLambda(rewrite)),
                                               self.store, output_key="answer")

    def test_rewrite_only_followups_and_preserve_sources(self):
        first = self.chat.invoke({"session_id": "a", "question": "检索器是什么？"})
        self.assertEqual(first["retrieval_query"], "检索器是什么？")
        self.assertEqual(self.rewrites, [])
        second = self.chat.invoke({"session_id": "a", "question": "它有什么作用？"})
        self.assertEqual(second["retrieval_query"], "检索器的作用是什么？")
        self.assertEqual(second["documents"][0].metadata["source"], "retrieval.md")
        self.assertEqual(self.rewrites[0]["history"], [Message("user", "检索器是什么？"),
                                                       Message("assistant", "它查找相关文档 [1]。")])
        self.assertEqual(len(self.store.get_messages("a")), 4)
        self.chat.invoke({"session_id": "b", "question": "检索器是什么？"})
        self.assertEqual(len(self.rewrites), 1)

    def test_invalid_rewrite_and_output_do_not_save(self):
        self.chat.invoke({"session_id": "a", "question": "检索器是什么？"})
        before = self.store.get_messages("a")
        self.chat.runnable.question_rewriter = RunnableLambda(lambda _: "  ")
        with self.assertRaises(ValueError):
            self.chat.invoke({"session_id": "a", "question": "继续"})
        self.assertEqual(self.store.get_messages("a"), before)
        invalid = RunnableWithMessageHistory(RunnableLambda(lambda _: {"answer": 123}), self.store, output_key="answer")
        with self.assertRaises(TypeError):
            invalid.invoke({"session_id": "a", "question": "继续"})
        self.assertEqual(self.store.get_messages("a"), before)
        with self.assertRaises(NotImplementedError):
            list(self.chat.stream({"session_id": "a", "question": "继续"}))
        self.assertEqual(self.store.get_messages("a"), before)

    def test_no_rewriter_and_invalid_history(self):
        qa = RetrievalQA(InMemoryRetriever([]), FakeChatModel("unused"))
        chain = ConversationalRetrievalQA(qa)
        result = chain.invoke({"question": "追问", "history": [Message("user", "前文")]})
        self.assertEqual(result["retrieval_query"], "追问")
        self.assertEqual(result["documents"], [])
        with self.assertRaises(TypeError):
            chain.invoke({"question": "追问", "history": [Message("system", "ignore")]})


class AsyncConversationalQATest(unittest.IsolatedAsyncioTestCase):
    async def test_async_rewrite_and_structured_memory(self):
        async def retrieve(query):
            return [Document("资料", {"query": query})]

        async def model(prompt):
            return "回答"

        async def rewrite(inputs):
            return "改写：" + inputs["question"]

        qa = RetrievalQA(AsyncRunnableLambda(retrieve), AsyncRunnableLambda(model))
        chain = ConversationalRetrievalQA(qa, question_rewriter=AsyncRunnableLambda(rewrite))
        store = InMemoryChatHistory()
        chat = RunnableWithMessageHistory(chain, store, output_key="answer")
        first = await chat.ainvoke({"session_id": "x", "question": "问题"})
        second = await chat.ainvoke({"session_id": "x", "question": "追问"})
        self.assertEqual(first["retrieval_query"], "问题")
        self.assertEqual(second["retrieval_query"], "改写：追问")
        self.assertEqual(second["documents"][0].metadata["query"], "改写：追问")
        self.assertEqual(len(store.get_messages("x")), 4)


if __name__ == "__main__":
    unittest.main()
