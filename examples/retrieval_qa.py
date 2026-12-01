"""A document-to-answer workflow with optional compatible model services."""
import argparse
import os
from pathlib import Path
from smartlangchain import (DirectoryLoader, FakeChatModel, InMemoryRetriever, InMemoryVectorStore,
                            OpenAICompatibleChatModel, OpenAICompatibleEmbeddings, RetrievalQA,
                            TextSplitter)


def main():
    parser = argparse.ArgumentParser(description="演示带来源的检索问答，默认离线运行。")
    parser.add_argument("--real-model", action="store_true", help="使用兼容的聊天和嵌入模型服务")
    parser.add_argument("--question", default="检索器如何查找文档？", help="要查询的问题")
    parser.add_argument("--directory", type=Path, default=Path(__file__).parent / "data",
                        help="包含 UTF-8 文本或 Markdown 文件的目录（默认使用示例资料）")
    parser.add_argument("--top-k", type=int, default=1, help="最多使用的资料片段数（默认 1）")
    parser.add_argument("--min-score", type=float, default=None,
                        help="真实模型模式的最低余弦相似度，范围 -1 到 1（默认不过滤）")
    args = parser.parse_args()
    if not args.question.strip():
        parser.error("问题不能为空")
    if args.top_k < 1:
        parser.error("--top-k 必须为正整数")
    if args.min_score is not None:
        if not -1 <= args.min_score <= 1:
            parser.error("--min-score 必须在 -1 到 1 之间")
        if not args.real_model:
            parser.error("--min-score 仅适用于 --real-model")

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
        embedding_key = os.environ.get("SMARTLANGCHAIN_EMBEDDING_API_KEY")
        embedding_url = os.environ.get("SMARTLANGCHAIN_EMBEDDING_BASE_URL")
        if embedding_key is not None or embedding_url is not None:
            if not embedding_key or not embedding_key.strip() or not embedding_url or not embedding_url.strip():
                parser.error("独立嵌入服务需同时设置 SMARTLANGCHAIN_EMBEDDING_API_KEY 和 "
                             "SMARTLANGCHAIN_EMBEDDING_BASE_URL")
        else:
            embedding_key = os.environ["SMARTLANGCHAIN_API_KEY"]
            embedding_url = os.environ["SMARTLANGCHAIN_BASE_URL"]
        embeddings = OpenAICompatibleEmbeddings(model=os.environ["SMARTLANGCHAIN_EMBEDDING_MODEL"],
                                                 api_key=embedding_key, base_url=embedding_url)
        model = OpenAICompatibleChatModel(model=os.environ["SMARTLANGCHAIN_MODEL"],
                                          api_key=os.environ["SMARTLANGCHAIN_API_KEY"],
                                          base_url=os.environ["SMARTLANGCHAIN_BASE_URL"])
        store = InMemoryVectorStore(embeddings)
        store.add_documents(chunks)
        retriever = store.as_retriever(k=args.top_k, min_score=args.min_score)
    else:
        retriever = InMemoryRetriever(chunks, k=args.top_k)
        model = FakeChatModel("离线演示：已检索到资料，接入真实模型后可生成回答。")

    qa = RetrievalQA(retriever, model)
    result = qa.invoke(args.question)
    print(result["answer"])
    for index, document in enumerate(result["documents"], start=1):
        print(f"参考文件 [{index}]:", Path(document.metadata["source"]).relative_to(args.directory.resolve()))
        print("参考片段:", document.text.strip())


if __name__ == "__main__":
    main()
