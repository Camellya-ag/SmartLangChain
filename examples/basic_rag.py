"""Offline RAG composition, optionally backed by a compatible chat endpoint."""
import argparse
import os
from smartlangchain import (Document, FakeChatModel, InMemoryRetriever,
                            OpenAICompatibleChatModel, PromptTemplate,
                            RunnableParallel, StringOutputParser, TextSplitter)

def main():
    parser = argparse.ArgumentParser(description="演示检索和模型链，默认使用离线模型。")
    parser.add_argument("--real-model", action="store_true", help="使用环境变量配置的兼容模型服务")
    args = parser.parse_args()
    if args.real_model:
        names = ("SMARTLANGCHAIN_API_KEY", "SMARTLANGCHAIN_BASE_URL", "SMARTLANGCHAIN_MODEL")
        missing = [name for name in names if not os.environ.get(name, "").strip()]
        if missing:
            parser.error("使用 --real-model 前请设置：" + ", ".join(missing))
        model = OpenAICompatibleChatModel(
            model=os.environ["SMARTLANGCHAIN_MODEL"], api_key=os.environ["SMARTLANGCHAIN_API_KEY"],
            base_url=os.environ["SMARTLANGCHAIN_BASE_URL"])
    else:
        model = FakeChatModel("示例回答：检索器查找文档，提示模板把上下文交给模型。")

    documents = [Document("链将多个组件串联。检索器根据问题查找相关文档。", {"source": "guide"}),
                 Document("提示模板把问题和上下文组合成模型输入。", {"source": "guide"})]
    chunks = TextSplitter(chunk_size=30, chunk_overlap=5).split_documents(documents)
    retriever = InMemoryRetriever(chunks, k=2)
    chain = (RunnableParallel({"question": lambda question: question,
                               "context": retriever | (lambda docs: "\n".join(doc.text for doc in docs))})
             | PromptTemplate("根据上下文回答问题。如果上下文不足，请说明。\n上下文：{context}\n问题：{question}")
             | model | StringOutputParser())
    print(chain.invoke("检索器和提示模板有什么作用？"))

if __name__ == "__main__":
    main()
