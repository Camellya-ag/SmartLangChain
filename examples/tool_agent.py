"""Demonstrate the model/tool loop without network access."""
from smartlangchain import AssistantTurn, Tool, ToolAgent, ToolCall, ToolCallingModel, ToolRegistry


def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


class DemoModel(ToolCallingModel):
    def complete(self, messages, tools):
        if messages[-1]["role"] == "tool":
            return AssistantTurn("计算结果：" + messages[-1]["content"])
        return AssistantTurn(None, (ToolCall("call-1", "add", '{"a": 12, "b": 30}'),))


if __name__ == "__main__":
    agent = ToolAgent(DemoModel(), ToolRegistry([Tool(add)]))
    print(agent.invoke("12 加 30 等于多少？"))
