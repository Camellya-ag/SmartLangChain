"""Stream a response while saving completed turns for a later call."""
from contextlib import closing
from smartlangchain import (ChatPromptTemplate, InMemoryChatHistory, MessagesPlaceholder,
                            Runnable, RunnableWithMessageHistory)


class DemoModel(Runnable):
    def invoke(self, messages):
        return "".join(self.stream(messages))

    def stream(self, messages):
        yield "收到："
        yield messages[-1].content


if __name__ == "__main__":
    prompt = ChatPromptTemplate([MessagesPlaceholder("history"), ("user", "{question}")])
    store = InMemoryChatHistory()
    conversation = RunnableWithMessageHistory(prompt | DemoModel(), store)
    with closing(conversation.stream({"session_id": "demo", "question": "你好"})) as chunks:
        for chunk in chunks:
            print(chunk, end="", flush=True)
    print("\n保存消息数：", len(store.get_messages("demo")))
