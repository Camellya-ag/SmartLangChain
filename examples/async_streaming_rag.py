"""Stream retrieval events and save the answer to conversation history."""
import asyncio
from contextlib import aclosing

from smartlangchain import (ConversationalRetrievalQA, Document, InMemoryChatHistory, InMemoryRetriever,
                            RetrievalQA, Runnable, RunnableWithMessageHistory)


class DemoModel(Runnable):
    def invoke(self, prompt):
        return "检索器查找相关文档。"

    async def astream(self, prompt):
        yield "检索器"
        yield "查找相关文档。"


async def main():
    retriever = InMemoryRetriever([Document("检索器查找相关文档。", {"source": "guide"})])
    chat = RunnableWithMessageHistory(ConversationalRetrievalQA(RetrievalQA(retriever, DemoModel())),
                                      InMemoryChatHistory(), output_key="answer")
    async with aclosing(chat.astream_events({"session_id": "demo", "question": "检索器是什么？"})) as events:
        async for event in events:
            print(event)


if __name__ == "__main__":
    asyncio.run(main())
