"""Reuse document and query embeddings across cache instances."""
from pathlib import Path
from tempfile import TemporaryDirectory

from smartlangchain import CachedEmbeddings, HashEmbeddings, SQLiteEmbeddingCache


def main():
    with TemporaryDirectory() as directory:
        path = Path(directory) / "embeddings.sqlite"
        embeddings = CachedEmbeddings(HashEmbeddings(128), SQLiteEmbeddingCache(path), namespace="hash-v1-dim128")
        embeddings.embed_documents(["检索文档", "检索文档"])
        embeddings.embed_query("检索文档")
        reopened = SQLiteEmbeddingCache(path)
        print("持久化缓存项数：", len(reopened))


if __name__ == "__main__":
    main()
