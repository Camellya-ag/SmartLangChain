"""Demonstrate the model/tool loop without network access."""
from smartlangchain import (AssistantTurn, InMemoryChatHistory, RunnableWithMessageHistory,
                            Tool, ToolAgent, ToolCall, ToolCallingModel, ToolRegistry)


def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


class DemoModel(ToolCallingModel):
    def complete(self, messages, tools):
        if messages[-1]["role"] == "tool":
            return AssistantTurn("计算结果：" + messages[-1]["content"])
        return AssistantTurn(None, (ToolCall("call-1", "add", '{"a": 12, "b": 30}'),))


if __name__ == "__main__":
    # A local policy approves only the registered arithmetic tool.
    agent = ToolAgent(DemoModel(), ToolRegistry([Tool(add)]),
                      tool_policy=lambda calls: all(call.name == "add" for call in calls))
    conversation = RunnableWithMessageHistory(agent, InMemoryChatHistory(), max_turns=3)
    print(conversation.invoke({"session_id": "demo", "question": "12 加 30 等于多少？"}))
    print(conversation.invoke({"session_id": "demo", "question": "再算一次"}))
