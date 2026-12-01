"""Offline multi-turn retrieval with a deliberately simple follow-up rewriter."""
from smartlangchain import (ConversationalRetrievalQA, Document, FakeChatModel, InMemoryChatHistory,
                            InMemoryRetriever, RetrievalQA, RunnableLambda, RunnableWithMessageHistory)

documents = [Document("检索器根据问题查找相关文档。", {"source": "guide.md"})]
qa = RetrievalQA(InMemoryRetriever(documents), FakeChatModel("检索器用于查找文档 [1]。"))


def rewrite(inputs):
    # An application can replace this with a prompt and model that resolve references.
    return "检索器 " + inputs["question"]


chain = ConversationalRetrievalQA(qa, question_rewriter=RunnableLambda(rewrite))
conversation = RunnableWithMessageHistory(chain, InMemoryChatHistory(), output_key="answer")

if __name__ == "__main__":
    for question in ("检索器是什么？", "它有什么作用？"):
        result = conversation.invoke({"session_id": "demo", "question": question})
        print("检索问题：", result["retrieval_query"])
        print("回答：", result["answer"])
        print("来源：", [document.metadata["source"] for document in result["documents"]])
