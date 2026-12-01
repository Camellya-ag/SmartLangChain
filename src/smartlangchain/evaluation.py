"""Deterministic retrieval metrics for small, labelled datasets."""
from collections.abc import Callable
from dataclasses import dataclass
import math
from typing import Any

from .core import Runnable, as_runnable
from .documents import Document


@dataclass(frozen=True)
class RetrievalExample:
    question: str
    relevant_ids: frozenset[str]

    def __post_init__(self):
        if not isinstance(self.question, str) or not self.question.strip():
            raise ValueError("question must be a nonempty string")
        if not isinstance(self.relevant_ids, (set, frozenset, list, tuple)):
            raise TypeError("relevant_ids must be a collection of strings")
        ids = frozenset(self.relevant_ids)
        if not ids or not all(isinstance(value, str) and value.strip() for value in ids):
            raise ValueError("relevant_ids must contain at least one nonempty string")
        object.__setattr__(self, "relevant_ids", ids)


@dataclass(frozen=True)
class RetrievalCaseResult:
    question: str
    retrieved_ids: tuple[str, ...]
    relevant_ids: frozenset[str]
    precision: float
    recall: float
    reciprocal_rank: float
    hit: bool
    average_precision: float | None = None
    ndcg: float | None = None


@dataclass(frozen=True)
class RetrievalReport:
    k: int
    cases: tuple[RetrievalCaseResult, ...]
    precision: float
    recall: float
    mean_reciprocal_rank: float
    hit_rate: float
    mean_average_precision: float | None = None
    mean_ndcg: float | None = None


def _source_id(document: Document) -> str:
    if not isinstance(document.metadata, dict):
        raise TypeError("Document metadata must be a dict")
    return document.metadata["source"]


class RetrievalEvaluator:
    """Evaluate document IDs at k; failures propagate instead of being silently skipped."""

    def __init__(self, retriever: Runnable, *, k: int = 4, document_id: Callable[[Document], str] | None = None):
        self.retriever = as_runnable(retriever)
        if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
            raise ValueError("k must be a positive integer")
        if document_id is not None and not callable(document_id):
            raise TypeError("document_id must be callable")
        self.k = k
        self.document_id = _source_id if document_id is None else document_id

    @staticmethod
    def _examples(examples: list[RetrievalExample]) -> None:
        if not isinstance(examples, list) or not examples:
            raise ValueError("examples must be a nonempty list")
        if not all(isinstance(example, RetrievalExample) for example in examples):
            raise TypeError("examples must contain RetrievalExample objects")

    def _case(self, example: RetrievalExample, documents: Any) -> RetrievalCaseResult:
        if not isinstance(documents, list) or not all(isinstance(doc, Document) for doc in documents):
            raise TypeError("retriever must return a list of Documents")
        ids = []
        for document in documents[:self.k]:
            identity = self.document_id(document)
            if not isinstance(identity, str) or not identity.strip():
                raise ValueError("document_id must return a nonempty string")
            ids.append(identity)
        hits = set(ids) & example.relevant_ids
        first_rank = next((rank for rank, identity in enumerate(ids, 1) if identity in example.relevant_ids), None)
        seen_relevant = set()
        precision_sum, dcg = 0.0, 0.0
        for rank, identity in enumerate(ids, 1):
            if identity in example.relevant_ids and identity not in seen_relevant:
                seen_relevant.add(identity)
                precision_sum += len(seen_relevant) / rank
                dcg += 1 / math.log2(rank + 1)
        ideal_dcg = sum(1 / math.log2(rank + 1) for rank in range(1, min(self.k, len(example.relevant_ids)) + 1))
        return RetrievalCaseResult(example.question, tuple(ids), example.relevant_ids,
                                   len(hits) / self.k, len(hits) / len(example.relevant_ids),
                                   1 / first_rank if first_rank else 0.0, bool(hits),
                                   precision_sum / len(example.relevant_ids), dcg / ideal_dcg)

    def _report(self, cases: list[RetrievalCaseResult]) -> RetrievalReport:
        count = len(cases)
        return RetrievalReport(self.k, tuple(cases), sum(case.precision for case in cases) / count,
                               sum(case.recall for case in cases) / count,
                               sum(case.reciprocal_rank for case in cases) / count,
                               sum(case.hit for case in cases) / count,
                               sum(case.average_precision for case in cases) / count,
                               sum(case.ndcg for case in cases) / count)

    def evaluate(self, examples: list[RetrievalExample]) -> RetrievalReport:
        self._examples(examples)
        return self._report([self._case(example, self.retriever.invoke(example.question)) for example in examples])

    async def aevaluate(self, examples: list[RetrievalExample]) -> RetrievalReport:
        self._examples(examples)
        cases = []
        for example in examples:
            cases.append(self._case(example, await self.retriever.ainvoke(example.question)))
        return self._report(cases)
