"""Incrementally load, split and index records in small batches."""
from contextlib import closing
from itertools import islice
from pathlib import Path

from smartlangchain import BoundaryTextSplitter, InMemoryRetriever, JSONLinesLoader

path = Path(__file__).parent / "data" / "documents.jsonl"
loader = JSONLinesLoader(path, metadata_keys=("category",))
splitter = BoundaryTextSplitter(chunk_size=20, chunk_overlap=3)
retriever = InMemoryRetriever([], k=2, where={"category": "guide"})

if __name__ == "__main__":
    with closing(splitter.iter_split_documents(loader.lazy_load())) as chunks:
        while batch := list(islice(chunks, 2)):
            retriever.add_documents(batch)
    for document in retriever.invoke("检索文档"):
        print(f"第 {document.metadata['line']} 行：{document.text}")
