"""Offline RAG composition, optionally backed by a compatible chat endpoint."""
import os
from smartlangchain import (Document, FakeChatModel, InMemoryRetriever,
                            OpenAICompatibleChatModel, PromptTemplate,
                            RunnableParallel, StringOutputParser, TextSplitter)

documents = [Document("链将多个组件串联。检索器根据问题查找相关文档。", {"source": "guide"}),
             Document("提示模板把问题和上下文组合成模型输入。", {"source": "guide"})]
chunks = TextSplitter(chunk_size=30, chunk_overlap=5).split_documents(documents)
retriever = InMemoryRetriever(chunks, k=2)
model = FakeChatModel("示例回答：检索器查找文档，提示模板把上下文交给模型。")
key = os.getenv("SMARTLANGCHAIN_API_KEY")
if key:
    model = OpenAICompatibleChatModel(
        model=os.environ["SMARTLANGCHAIN_MODEL"], api_key=key,
        base_url=os.environ["SMARTLANGCHAIN_BASE_URL"])

chain = (RunnableParallel({"question": lambda q: q,
                           "context": retriever | (lambda docs: "\n".join(d.text for d in docs))})
         | PromptTemplate("根据上下文回答问题。如果上下文不足，请说明。\n上下文：{context}\n问题：{question}")
         | model | StringOutputParser())

if __name__ == "__main__":
    print(chain.invoke("检索器和提示模板有什么作用？"))
