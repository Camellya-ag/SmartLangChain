"""Fuse lexical and vector retrieval with reciprocal rank fusion."""
from smartlangchain import (BM25Retriever, Document, EnsembleRetriever, HashEmbeddings,
                            InMemoryVectorStore)

documents = [Document("检索器查找相关文档", {"source": "retrieval.md", "start": 0, "group": "guide"}),
             Document("提示模板组合问题和上下文", {"source": "prompt.md", "start": 0, "group": "guide"}),
             Document("检索内部资料", {"source": "internal.md", "start": 0, "group": "internal"})]
where = {"group": "guide"}
lexical = BM25Retriever(documents, k=2, where=where)
store = InMemoryVectorStore(HashEmbeddings())
store.add_documents(documents)
hybrid = EnsembleRetriever([lexical, store.as_retriever(k=2, min_score=0.1, where=where)], weights=[1, 1], k=2)

if __name__ == "__main__":
    for document in hybrid.invoke("检索文档"):
        print(document.metadata["source"], document.text)
