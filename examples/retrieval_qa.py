"""A local document-to-answer workflow with explicit source documents."""
from pathlib import Path
from smartlangchain import (DirectoryLoader, FakeChatModel, HashEmbeddings, InMemoryVectorStore,
                            RetrievalQA, TextSplitter)

source = Path(__file__).parent / "data"
documents = DirectoryLoader(source).load()
chunks = TextSplitter(chunk_size=100, chunk_overlap=10).split_documents(documents)
store = InMemoryVectorStore(HashEmbeddings())
store.add_documents(chunks)
qa = RetrievalQA(store.as_retriever(k=1, min_score=0.1),
                 FakeChatModel("示例回答：检索器查找相关文档 [1]。"))

if __name__ == "__main__":
    result = qa.invoke("检索器如何查找文档？")
    print(result["answer"])
    for document in result["documents"]:
        print("参考文件:", Path(document.metadata["source"]).name)
