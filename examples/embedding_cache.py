"""Share a bounded cache with an embedding provider."""
from smartlangchain import CachedEmbeddings, HashEmbeddings, InMemoryEmbeddingCache

cache = InMemoryEmbeddingCache(max_entries=100)
embeddings = CachedEmbeddings(HashEmbeddings(128), cache, namespace="hash-v1-dim128")

if __name__ == "__main__":
    embeddings.embed_documents(["检索文档", "检索文档"])
    embeddings.embed_query("检索文档")
    print("缓存项数：", len(cache))  # One document entry and one query entry.
