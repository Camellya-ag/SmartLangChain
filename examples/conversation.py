"""Two independent conversations using process-local memory and a fake model."""
from smartlangchain import (ChatPromptTemplate, FakeChatModel, InMemoryChatHistory,
                            MessagesPlaceholder, RunnableWithMessageHistory)


def reply(messages):
    previous_users = [message.content for message in messages[:-1] if message.role == "user"]
    previous = previous_users[-1] if previous_users else "（没有）"
    return f"上一条用户消息：{previous}；当前消息：{messages[-1].content}"


prompt = ChatPromptTemplate([("system", "你是一个助手。"), MessagesPlaceholder("history"),
                             ("user", "{question}")])
store = InMemoryChatHistory()
conversation = RunnableWithMessageHistory(prompt | FakeChatModel(reply), store, max_turns=3)

if __name__ == "__main__":
    for session, question in [("alice", "你好"), ("bob", "早上好"), ("alice", "我刚说了什么？")]:
        print(f"{session}: {conversation.invoke({'session_id': session, 'question': question})}")
