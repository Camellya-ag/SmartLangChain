"""A tiny lexical retriever, designed for transparent offline examples."""
import math
import re
from collections import Counter
from .core import Runnable
from .documents import Document


def _tokens(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", text.lower())
    return words


class InMemoryRetriever(Runnable):
    def __init__(self, documents: list[Document], k: int = 4):
        if k <= 0:
            raise ValueError("k must be positive")
        self.documents = list(documents)
        self.k = k
        self.vectors = [Counter(_tokens(doc.text)) for doc in self.documents]

    def invoke(self, value: str) -> list[Document]:
        query = Counter(_tokens(value))
        query_norm = math.sqrt(sum(n * n for n in query.values()))
        if not query_norm:
            return []
        ranked = []
        for index, vector in enumerate(self.vectors):
            norm = math.sqrt(sum(n * n for n in vector.values()))
            score = sum(n * vector.get(term, 0) for term, n in query.items()) / (query_norm * norm) if norm else 0
            if score > 0:
                ranked.append((score, index))
        ranked.sort(key=lambda item: (-item[0], item[1]))
        return [self.documents[index] for _, index in ranked[:self.k]]
