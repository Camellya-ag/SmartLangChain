"""Offline labelled retrieval evaluation; replace the tiny dataset for real use."""
from smartlangchain import Document, InMemoryRetriever, RetrievalEvaluator, RetrievalExample

documents = [Document("检索器查找相关文档", {"source": "retrieval.md"}),
             Document("提示模板组合问题和上下文", {"source": "prompt.md"})]
examples = [RetrievalExample("检索文档", {"retrieval.md"}),
            RetrievalExample("提示模板", {"prompt.md"})]

if __name__ == "__main__":
    report = RetrievalEvaluator(InMemoryRetriever(documents, k=2), k=2).evaluate(examples)
    print(f"Hit@{report.k}: {report.hit_rate:.2f}")
    print(f"Precision@{report.k}: {report.precision:.2f}")
    print(f"Recall@{report.k}: {report.recall:.2f}")
    print(f"MRR@{report.k}: {report.mean_reciprocal_rank:.2f}")
    print(f"MAP@{report.k}: {report.mean_average_precision:.2f}")
    print(f"NDCG@{report.k}: {report.mean_ndcg:.2f}")
