"""Observe an offline agent's model requests and tool calls."""
from smartlangchain import (AssistantTurn, Tool, ToolAgent, ToolCall, ToolCallingModel, ToolRegistry,
                            TracedToolCallingModel, TracedToolRegistry)


def add(a: int, b: int) -> int:
    return a + b


class DemoModel(ToolCallingModel):
    def complete(self, messages, tools):
        if messages[-1]["role"] == "tool":
            return AssistantTurn(messages[-1]["content"])
        return AssistantTurn(None, (ToolCall("call-1", "add", '{"a":2,"b":3}'),))


def observe(event):
    print(event.name, event.phase)


if __name__ == "__main__":
    model = TracedToolCallingModel(DemoModel(), observe)
    tools = TracedToolRegistry(ToolRegistry([Tool(add)]), observe)
    print("结果：", ToolAgent(model, tools).invoke("2 加 3"))
