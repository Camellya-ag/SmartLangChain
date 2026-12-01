"""Load JSON Lines records and search a selected category offline."""
from pathlib import Path

from smartlangchain import BM25Retriever, JSONLinesLoader

path = Path(__file__).parent / "data" / "documents.jsonl"
documents = JSONLinesLoader(path, metadata_keys=("category",)).load()
retriever = BM25Retriever(documents, k=2, where={"category": "guide"})

if __name__ == "__main__":
    for document in retriever.invoke("检索文档"):
        print(f"第 {document.metadata['line']} 行: {document.text}")
