"""Rewrite follow-up questions using history; optionally use a real chat model."""
import argparse
import os
from pathlib import Path

from smartlangchain import (ChatPromptTemplate, ConversationalRetrievalQA, DirectoryLoader, Document, FakeChatModel,
                            InMemoryChatHistory, InMemoryRetriever, MessagesPlaceholder,
                            OpenAICompatibleChatModel, RetrievalQA, RunnableLambda, RunnableWithMessageHistory,
                            TextSplitter)


def main():
    parser = argparse.ArgumentParser(description="演示使用历史改写多轮检索问题，默认离线运行。")
    parser.add_argument("--real-model", action="store_true", help="使用兼容的聊天模型服务")
    parser.add_argument("--interactive", action="store_true", help="连续输入问题；输入 exit 或退出结束")
    parser.add_argument("--directory", type=Path, help="读取目录中的 UTF-8 文本和 Markdown 文档")
    parser.add_argument("--top-k", type=int, default=4, help="最多使用的资料片段数（默认 4）")
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k 必须为正整数")
    if args.directory is not None:
        try:
            documents = DirectoryLoader(args.directory).load()
        except (OSError, UnicodeError) as exc:
            parser.error(f"无法读取文档目录：{exc}")
        documents = [chunk for chunk in TextSplitter(chunk_size=100, chunk_overlap=10).split_documents(documents)
                     if chunk.text.strip()]
        if not documents:
            parser.error("文档目录中没有可用的 .txt 或 .md 内容")
    else:
        documents = [Document("检索器根据问题查找相关文档。", {"source": "guide.md"})]

    if args.real_model:
        names = ("SMARTLANGCHAIN_API_KEY", "SMARTLANGCHAIN_BASE_URL", "SMARTLANGCHAIN_MODEL")
        missing = [name for name in names if not os.environ.get(name, "").strip()]
        if missing:
            parser.error("使用 --real-model 前请设置：" + ", ".join(missing))
        model = OpenAICompatibleChatModel(model=os.environ["SMARTLANGCHAIN_MODEL"],
                                          api_key=os.environ["SMARTLANGCHAIN_API_KEY"],
                                          base_url=os.environ["SMARTLANGCHAIN_BASE_URL"])
        rewrite_prompt = ChatPromptTemplate([
            ("system", "结合对话历史，将最后的问题改写成独立的检索问题。只输出改写后的问题，不要回答。"),
            MessagesPlaceholder("history"),
            ("user", "{question}"),
        ])
        rewriter = rewrite_prompt | model
    else:
        model = FakeChatModel("离线演示：已检索到资料，接入真实模型后可生成回答。")
        # A simple lexical fallback, not a semantic question rewrite.
        rewriter = RunnableLambda(lambda inputs: " ".join(
            [message.content for message in inputs["history"] if message.role == "user"] + [inputs["question"]]))

    qa = RetrievalQA(InMemoryRetriever(documents, k=args.top_k), model)
    chain = ConversationalRetrievalQA(qa, question_rewriter=rewriter)
    conversation = RunnableWithMessageHistory(chain, InMemoryChatHistory(), output_key="answer", max_turns=3)

    def ask(question):
        result = conversation.invoke({"session_id": "demo", "question": question})
        print("原问题：", question)
        print("检索问题：", result["retrieval_query"])
        print("回答：", result["answer"])
        sources = [document.metadata["source"] for document in result["documents"]]
        if args.directory is not None:
            sources = [str(Path(source).relative_to(args.directory.resolve())) for source in sources]
        print("来源：", sources)

    if args.interactive:
        print("输入问题，输入 exit 或退出结束。")
        while True:
            try:
                question = input("问题：").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if question.lower() == "exit" or question == "退出":
                break
            if question:
                ask(question)
    else:
        for question in ("检索器是什么？", "它有什么作用？"):
            ask(question)


if __name__ == "__main__":
    main()
