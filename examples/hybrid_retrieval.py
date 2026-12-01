"""Fuse lexical and vector retrieval with reciprocal rank fusion."""
from smartlangchain import (Document, EnsembleRetriever, HashEmbeddings, InMemoryRetriever,
                            InMemoryVectorStore)

documents = [Document("检索器查找相关文档", {"source": "retrieval.md", "start": 0}),
             Document("提示模板组合问题和上下文", {"source": "prompt.md", "start": 0})]
lexical = InMemoryRetriever(documents, k=2)
store = InMemoryVectorStore(HashEmbeddings())
store.add_documents(documents)
hybrid = EnsembleRetriever([lexical, store.as_retriever(k=2, min_score=0.1)], weights=[1, 1], k=2)

if __name__ == "__main__":
    for document in hybrid.invoke("检索文档"):
        print(document.metadata["source"], document.text)
