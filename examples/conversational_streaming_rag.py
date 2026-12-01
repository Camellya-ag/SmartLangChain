"""Stream sources and answer while retaining completed conversation turns."""
from contextlib import closing
from smartlangchain import (ConversationalRetrievalQA, Document, FakeChatModel, InMemoryChatHistory,
                            InMemoryRetriever, RetrievalQA, RunnableLambda, RunnableWithMessageHistory)

retriever = InMemoryRetriever([Document("检索器查找相关文档。", {"source": "guide.md"})])
qa = RetrievalQA(retriever, FakeChatModel("检索器用于查找文档 [1]。"))
rewrite = RunnableLambda(lambda inputs: "检索器 " + inputs["question"])
chat = RunnableWithMessageHistory(ConversationalRetrievalQA(qa, question_rewriter=rewrite),
                                  InMemoryChatHistory(), output_key="answer")

if __name__ == "__main__":
    for question in ("检索器是什么？", "它有什么作用？"):
        with closing(chat.stream_events({"session_id": "demo", "question": question})) as events:
            for event in events:
                if event["type"] == "query":
                    print("检索问题：", event["text"])
                elif event["type"] == "sources":
                    print("来源：", [doc.metadata["source"] for doc in event["documents"]])
                elif event["type"] == "delta":
                    print(event["text"], end="", flush=True)
                elif event["type"] == "end":
                    print("\n已保存")
