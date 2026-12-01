"""Offline vector retrieval wired into a simple RAG chain."""
from smartlangchain import (Document, FakeChatModel, HashEmbeddings, InMemoryVectorStore,
                            PromptTemplate, RunnableParallel)

store = InMemoryVectorStore(HashEmbeddings())
store.add_documents([Document("检索器负责查找相关文档", {"source": "retriever"}),
                     Document("提示模板组合问题和上下文", {"source": "prompt"})])
retriever = store.as_retriever(k=1)
chain = (RunnableParallel({"question": lambda question: question,
                           "context": retriever | (lambda docs: "\n".join(doc.text for doc in docs))})
         | PromptTemplate("上下文：{context}\n问题：{question}")
         | FakeChatModel(lambda prompt: f"模型收到的提示：\n{prompt}"))

if __name__ == "__main__":
    print(chain.invoke("检索器如何查找文档"))
