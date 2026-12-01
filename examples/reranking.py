"""Rerank retrieved documents with an offline demonstration scorer."""
from smartlangchain import Document, InMemoryRetriever, RerankingRetriever

documents = [Document("检索器根据关键词查找资料", {"source": "keyword.md"}),
             Document("检索器还可以使用向量查找语义相似文档", {"source": "vector.md"})]
retriever = InMemoryRetriever(documents, k=2)
reranker = RerankingRetriever(retriever, lambda item: float("向量" in item["document"].text), k=2)

if __name__ == "__main__":
    for document, score in reranker.invoke_with_scores("检索器查找资料"):
        print(document.metadata["source"], f"score={score:.1f}", document.text)
