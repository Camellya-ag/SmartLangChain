"""Rewrite follow-up questions using history; optionally use a real chat model."""
import argparse
import os

from smartlangchain import (ChatPromptTemplate, ConversationalRetrievalQA, Document, FakeChatModel,
                            InMemoryChatHistory, InMemoryRetriever, MessagesPlaceholder,
                            OpenAICompatibleChatModel, RetrievalQA, RunnableWithMessageHistory)


def main():
    parser = argparse.ArgumentParser(description="演示使用历史改写多轮检索问题，默认离线运行。")
    parser.add_argument("--real-model", action="store_true", help="使用兼容的聊天模型服务")
    parser.add_argument("--interactive", action="store_true", help="连续输入问题；输入 exit 或退出结束")
    args = parser.parse_args()
    if args.real_model:
        names = ("SMARTLANGCHAIN_API_KEY", "SMARTLANGCHAIN_BASE_URL", "SMARTLANGCHAIN_MODEL")
        missing = [name for name in names if not os.environ.get(name, "").strip()]
        if missing:
            parser.error("使用 --real-model 前请设置：" + ", ".join(missing))
        model = OpenAICompatibleChatModel(model=os.environ["SMARTLANGCHAIN_MODEL"],
                                          api_key=os.environ["SMARTLANGCHAIN_API_KEY"],
                                          base_url=os.environ["SMARTLANGCHAIN_BASE_URL"])
        rewrite_model = model
    else:
        model = FakeChatModel("离线演示：已检索到资料，接入真实模型后可生成回答。")
        rewrite_model = FakeChatModel("检索器有什么作用？")

    rewrite_prompt = ChatPromptTemplate([
        ("system", "结合对话历史，将最后的问题改写成独立的检索问题。只输出改写后的问题，不要回答。"),
        MessagesPlaceholder("history"),
        ("user", "{question}"),
    ])
    documents = [Document("检索器根据问题查找相关文档。", {"source": "guide.md"})]
    qa = RetrievalQA(InMemoryRetriever(documents), model)
    chain = ConversationalRetrievalQA(qa, question_rewriter=rewrite_prompt | rewrite_model)
    conversation = RunnableWithMessageHistory(chain, InMemoryChatHistory(), output_key="answer", max_turns=3)

    def ask(question):
        result = conversation.invoke({"session_id": "demo", "question": question})
        print("原问题：", question)
        print("检索问题：", result["retrieval_query"])
        print("回答：", result["answer"])
        print("来源：", [document.metadata["source"] for document in result["documents"]])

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
