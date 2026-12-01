"""Load bundled files, split them and perform offline vector retrieval."""
from pathlib import Path
from smartlangchain import BoundaryTextSplitter, DirectoryLoader, HashEmbeddings, InMemoryVectorStore

source = Path(__file__).parent / "data"
documents = DirectoryLoader(source).load()
chunks = BoundaryTextSplitter(chunk_size=100, chunk_overlap=10).split_documents(documents)
index = InMemoryVectorStore(HashEmbeddings())
index.add_documents(chunks)

if __name__ == "__main__":
    for doc, score in index.similarity_search_with_score("检索器如何查找文档？", k=1):
        print(f"{Path(doc.metadata['source']).name} (score={score:.3f}):\n{doc.text}")
