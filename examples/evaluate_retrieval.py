"""Compare two offline retrievers on a tiny labelled dataset."""
from smartlangchain import BM25Retriever, Document, InMemoryRetriever, RetrievalEvaluator, RetrievalExample

documents = [Document("apple banana banana banana", {"source": "mixed.txt"}),
             Document("apple", {"source": "apple.txt"}),
             Document("banana banana", {"source": "banana.txt"})]
examples = [RetrievalExample("apple banana", {"banana.txt"}),
            RetrievalExample("apple", {"apple.txt"})]

if __name__ == "__main__":
    for name, retriever in [("词项余弦", InMemoryRetriever(documents, k=2)),
                            ("BM25", BM25Retriever(documents, k=2))]:
        report = RetrievalEvaluator(retriever, k=2).evaluate(examples)
        print(f"{name}: Hit@{report.k}={report.hit_rate:.2f}, MRR@{report.k}={report.mean_reciprocal_rank:.2f}")
        for case in report.cases:
            print(f"  {case.question}: 返回={list(case.retrieved_ids)}, 标注={sorted(case.relevant_ids)}, 命中={case.hit}")
