"""A document-to-answer workflow with optional compatible model services."""
import argparse
import os
from pathlib import Path
from smartlangchain import (DirectoryLoader, FakeChatModel, HashEmbeddings, InMemoryVectorStore,
                            OpenAICompatibleChatModel, OpenAICompatibleEmbeddings, RetrievalQA,
                            TextSplitter)


def main():
    parser = argparse.ArgumentParser(description="演示带来源的检索问答，默认离线运行。")
    parser.add_argument("--real-model", action="store_true", help="使用兼容的聊天和嵌入模型服务")
    parser.add_argument("--question", default="检索器如何查找文档？", help="要查询的问题")
    parser.add_argument("--directory", type=Path, default=Path(__file__).parent / "data",
                        help="包含 UTF-8 文本或 Markdown 文件的目录（默认使用示例资料）")
    args = parser.parse_args()
    if not args.question.strip():
        parser.error("问题不能为空")

    try:
        documents = DirectoryLoader(args.directory).load()
    except (OSError, UnicodeError) as exc:
        parser.error(f"无法读取文档目录：{exc}")
    chunks = [chunk for chunk in TextSplitter(chunk_size=100, chunk_overlap=10).split_documents(documents)
              if chunk.text.strip()]
    if not chunks:
        parser.error("文档目录中没有可用的 .txt 或 .md 内容")

    if args.real_model:
        names = ("SMARTLANGCHAIN_API_KEY", "SMARTLANGCHAIN_BASE_URL", "SMARTLANGCHAIN_MODEL",
                 "SMARTLANGCHAIN_EMBEDDING_MODEL")
        missing = [name for name in names if not os.environ.get(name, "").strip()]
        if missing:
            parser.error("使用 --real-model 前请设置：" + ", ".join(missing))
        credentials = {"api_key": os.environ["SMARTLANGCHAIN_API_KEY"],
                       "base_url": os.environ["SMARTLANGCHAIN_BASE_URL"]}
        embeddings = OpenAICompatibleEmbeddings(model=os.environ["SMARTLANGCHAIN_EMBEDDING_MODEL"], **credentials)
        model = OpenAICompatibleChatModel(model=os.environ["SMARTLANGCHAIN_MODEL"], **credentials)
        min_score = None
    else:
        embeddings = HashEmbeddings()
        model = FakeChatModel("示例回答：检索器查找相关文档 [1]。")
        min_score = 0.1

    store = InMemoryVectorStore(embeddings)
    store.add_documents(chunks)
    qa = RetrievalQA(store.as_retriever(k=1, min_score=min_score), model)
    result = qa.invoke(args.question)
    print(result["answer"])
    for document in result["documents"]:
        print("参考文件:", Path(document.metadata["source"]).name)


if __name__ == "__main__":
    main()
