"""Update both sides of an in-memory hybrid retriever together."""
from smartlangchain import Document, HashEmbeddings, InMemoryHybridIndex


def main():
    index = InMemoryHybridIndex([Document("旧检索资料", {"source": "guide.md"})], HashEmbeddings())
    print(index.replace_sources({"guide.md": [Document("新检索资料", {"source": "guide.md"})]}))
    for document in index.invoke("检索"):
        print(document.text)


if __name__ == "__main__":
    main()
