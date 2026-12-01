"""Connect a small custom retriever to RetrievalQA without network access."""
from copy import deepcopy

from smartlangchain import Document, FakeChatModel, PromptTemplate, RetrievalQA, Runnable


class KeywordRetriever(Runnable):
    """Return documents whose configured keyword appears in the question."""

    def __init__(self, entries):
        self.entries = deepcopy(entries)

    def invoke(self, question):
        if not isinstance(question, str):
            raise TypeError("question must be a string")
        return [deepcopy(document) for keyword, document in self.entries if keyword in question]


def main():
    retriever = KeywordRetriever([
        ("检索", Document("检索器从资料中查找相关内容。", {"source": "retrieval.md"})),
        ("链", Document("链将多个步骤组合起来。", {"source": "chain.md"})),
    ])
    qa = RetrievalQA(
        retriever,
        FakeChatModel(lambda prompt: "离线模型收到：\n" + prompt),
        prompt=PromptTemplate("参考资料：{context}\n问题：{question}"),
    )

    for question in ("检索器怎么工作？", "天气怎么样？"):
        result = qa.invoke(question)
        print("问题：", question)
        print("回答：", result["answer"])
        print("来源：", [document.metadata["source"] for document in result["documents"]])


if __name__ == "__main__":
    main()
