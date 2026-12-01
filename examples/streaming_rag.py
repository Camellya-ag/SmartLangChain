"""Stream source documents and answer chunks without a network dependency."""
from contextlib import closing
from smartlangchain import Document, InMemoryRetriever, RetrievalQA, Runnable


class DemoModel(Runnable):
    def invoke(self, prompt):
        return "".join(self.stream(prompt))

    def stream(self, prompt):
        yield "检索器"
        yield "用于查找文档 [1]。"


if __name__ == "__main__":
    retriever = InMemoryRetriever([Document("检索器根据问题查找文档。", {"source": "guide.md"})])
    qa = RetrievalQA(retriever, DemoModel())
    with closing(qa.stream_events("检索器的作用？")) as events:
        for event in events:
            if event["type"] == "sources":
                print("来源：", [doc.metadata["source"] for doc in event["documents"]])
            elif event["type"] == "delta":
                print(event["text"], end="", flush=True)
            elif event["type"] == "end":
                print("\n完成")
