"""Load CSV rows and search a selected category without network access."""
from pathlib import Path

from smartlangchain import BM25Retriever, CSVLoader

path = Path(__file__).parent / "data" / "catalog.csv"
rows = CSVLoader(path, content_columns=("title", "description"), metadata_columns=("category",)).load()
retriever = BM25Retriever(rows, k=2, where={"category": "guide"})

if __name__ == "__main__":
    for document in retriever.invoke("如何查找文档"):
        print(f"记录 {document.metadata['row']}: {document.text}")
