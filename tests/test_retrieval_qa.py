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

    def test_context_budget_and_sources_across_sync_and_stream(self):
        docs = [Document("甲乙", {"source": "a", "nested": [1]}), Document("丙丁戊", {"source": "b"})]
        chain = RetrievalQA(RunnableLambda(lambda _: docs), FakeChatModel(lambda prompt: prompt),
                            prompt=PromptTemplate("{context}"), max_context_chars=14)
        result = chain.invoke("q")
        self.assertEqual(result["answer"], "[1] 甲乙\n\n[2] 丙丁")
        self.assertEqual([doc.text for doc in result["documents"]], ["甲乙", "丙丁"])
        self.assertEqual(docs[1].text, "丙丁戊")
        result["documents"][0].metadata["nested"].append(2)
        self.assertEqual(docs[0].metadata["nested"], [1])
        events = list(chain.stream_events("q"))
        self.assertEqual([doc.text for doc in events[0]["documents"]], ["甲乙", "丙丁"])
        self.assertEqual("".join(e["text"] for e in events if e["type"] == "delta"), result["answer"])
        self.assertEqual(events[-1]["type"], "end")

    def test_context_budget_counts_labels_and_handles_empty(self):
        docs = [Document("x") for _ in range(10)]
        retriever = RunnableLambda(lambda _: docs)
        chain = RetrievalQA(retriever, FakeChatModel(lambda prompt: prompt),
                            prompt=PromptTemplate("{context}"), max_context_chars=69)
        result = chain.invoke("q")
        self.assertEqual(len(result["answer"]), 69)
        self.assertTrue(result["answer"].endswith("[10] x"))
        self.assertEqual(len(result["documents"]), 10)
        def forbidden(_):
            raise AssertionError("must not be called")
        tiny = RetrievalQA(retriever, RunnableLambda(forbidden), max_context_chars=4)
        self.assertEqual(tiny.invoke("q")["documents"], [])
        self.assertEqual(list(tiny.stream_events("q"))[0]["documents"], [])
        blank = RetrievalQA(RunnableLambda(lambda _: [Document("  ")]), RunnableLambda(forbidden),
                            max_context_chars=10)
        self.assertEqual(blank.invoke("q")["documents"], [])
        for invalid in (True, 1.5, "10"):
            with self.assertRaises(TypeError):
                RetrievalQA(retriever, FakeChatModel("ok"), max_context_chars=invalid)
        with self.assertRaises(ValueError):
            RetrievalQA(retriever, FakeChatModel("ok"), max_context_chars=0)


class AsyncRetrievalQATest(unittest.IsolatedAsyncioTestCase):
    async def test_blank_documents_are_skipped_without_context_budget(self):
        def forbidden(_):
            raise AssertionError("prompt or model must not run without usable documents")

        chain = RetrievalQA(lambda _: [Document(""), Document(" \n", {"source": "blank"})],
                            forbidden, prompt=forbidden)
        expected = {"answer": chain.no_documents_answer, "documents": []}
        self.assertEqual(chain.invoke("q"), expected)
        self.assertEqual(await chain.ainvoke("q"), expected)
        expected_events = [{"type": "sources", "documents": []},
                           {"type": "delta", "text": chain.no_documents_answer}, {"type": "end"}]
        self.assertEqual(list(chain.stream_events("q")), expected_events)
        self.assertEqual([event async for event in chain.astream_events("q")], expected_events)

        chain = RetrievalQA(lambda _: [Document("  "), Document("内容", {"source": "useful"})],
                            FakeChatModel(lambda prompt: prompt), prompt=PromptTemplate("{context}"))
        result = chain.invoke("q")
        self.assertEqual(result["answer"], "[1] 内容")
        self.assertEqual([doc.metadata["source"] for doc in result["documents"]], ["useful"])

    async def test_shared_retriever_documents_are_isolated_across_interfaces(self):
        document = Document("原始资料", {"source": "guide", "tags": ["original"]})
        chain = RetrievalQA(lambda _: [document], FakeChatModel(lambda prompt: prompt),
                            prompt=PromptTemplate("{context}"))
        result = chain.invoke("q")
        result["documents"][0].text = "changed"
        result["documents"][0].metadata["tags"].append("changed")
        async_result = await chain.ainvoke("q")
        async_result["documents"][0].metadata["tags"].append("async")
        events = chain.stream_events("q")
        sources = next(events)
        sources["documents"][0].text = "stream changed"
        self.assertEqual(next(events)["text"], "[1] 原始资料")
        events.close()
        async_events = chain.astream_events("q")
        async_sources = await anext(async_events)
        async_sources["documents"][0].text = "async stream changed"
        self.assertEqual((await anext(async_events))["text"], "[1] 原始资料")
        await async_events.aclose()
        self.assertEqual(document, Document("原始资料", {"source": "guide", "tags": ["original"]}))
        self.assertEqual(chain.invoke("q")["answer"], "[1] 原始资料")

    async def test_budget_skips_whitespace_only_excerpt_across_interfaces(self):
        documents = [Document("  重要内容", {"source": "first", "start": 3}),
                     Document("内容", {"source": "second", "start": 5})]
        chain = RetrievalQA(RunnableLambda(lambda _: documents), FakeChatModel(lambda prompt: prompt),
                            prompt=PromptTemplate("{context}"), max_context_chars=6)
        result = chain.invoke("q")
        self.assertEqual(result["answer"], "[1] 内容")
        self.assertEqual(result["documents"], [documents[1]])
        self.assertEqual(await chain.ainvoke("q"), result)
        events = list(chain.stream_events("q"))
        self.assertEqual(events[0]["documents"], result["documents"])
        self.assertEqual("".join(event["text"] for event in events if event["type"] == "delta"), result["answer"])
        self.assertEqual(documents[0].text, "  重要内容")
        later = RetrievalQA(RunnableLambda(lambda _: [Document("甲"), Document("  重要"), Document("乙")]),
                            FakeChatModel(lambda prompt: prompt), prompt=PromptTemplate("{context}"),
                            max_context_chars=13)
        self.assertEqual(later.invoke("q")["answer"], "[1] 甲\n\n[2] 乙")

    async def test_budget_with_no_usable_excerpt_skips_model(self):
        def forbidden(_):
            raise AssertionError("model or prompt must not run")

        chain = RetrievalQA(RunnableLambda(lambda _: [Document("  非空")]), RunnableLambda(forbidden),
                            prompt=RunnableLambda(forbidden), max_context_chars=6)
        expected = {"answer": chain.no_documents_answer, "documents": []}
        self.assertEqual(chain.invoke("q"), expected)
        self.assertEqual(await chain.ainvoke("q"), expected)
        self.assertEqual(list(chain.stream_events("q")), [{"type": "sources", "documents": []},
                                                          {"type": "delta", "text": chain.no_documents_answer},
                                                          {"type": "end"}])

    async def test_context_budget_async(self):
        chain = RetrievalQA(RunnableLambda(lambda _: [Document("中文资料")]),
                            FakeChatModel(lambda prompt: prompt),
                            prompt=PromptTemplate("{context}"), max_context_chars=6)
        result = await chain.ainvoke("q")
        self.assertEqual(result["answer"], "[1] 中文")
        self.assertEqual(result["documents"][0].text, "中文")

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
