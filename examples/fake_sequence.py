"""Run a deterministic multi-turn conversation without network access."""
from smartlangchain import (ChatPromptTemplate, FakeSequenceChatModel, InMemoryChatHistory,
                            MessagesPlaceholder, RunnableWithMessageHistory)

prompt = ChatPromptTemplate([MessagesPlaceholder("history"), ("user", "{question}")])
model = FakeSequenceChatModel(["检索器负责查找相关文档。", "它可以配合模型生成回答。"])
conversation = RunnableWithMessageHistory(prompt | model, InMemoryChatHistory())

if __name__ == "__main__":
    for question in ("检索器是什么？", "它有什么作用？"):
        print(conversation.invoke({"session_id": "demo", "question": question}))
