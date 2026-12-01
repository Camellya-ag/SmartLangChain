"""Demonstrate the model/tool loop, offline by default."""
import argparse
import os
from smartlangchain import (AssistantTurn, InMemoryChatHistory, RunnableWithMessageHistory,
                            OpenAICompatibleToolModel, Tool, ToolAgent, ToolCall, ToolCallingModel,
                            ToolRegistry)


def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


class DemoModel(ToolCallingModel):
    def complete(self, messages, tools):
        if messages[-1]["role"] == "tool":
            return AssistantTurn("计算结果：" + messages[-1]["content"])
        return AssistantTurn(None, (ToolCall("call-1", "add", '{"a": 12, "b": 30}'),))


def main():
    parser = argparse.ArgumentParser(description="演示工具调用，默认使用离线模型。")
    parser.add_argument("--real-model", action="store_true", help="使用支持工具调用的兼容模型服务")
    args = parser.parse_args()
    if args.real_model:
        names = ("SMARTLANGCHAIN_API_KEY", "SMARTLANGCHAIN_BASE_URL", "SMARTLANGCHAIN_MODEL")
        missing = [name for name in names if not os.environ.get(name, "").strip()]
        if missing:
            parser.error("使用 --real-model 前请设置：" + ", ".join(missing))
        model = OpenAICompatibleToolModel(model=os.environ["SMARTLANGCHAIN_MODEL"],
                                          api_key=os.environ["SMARTLANGCHAIN_API_KEY"],
                                          base_url=os.environ["SMARTLANGCHAIN_BASE_URL"])
    else:
        model = DemoModel()

    # The example permits only small additions, even when using a real model.
    def allow_small_additions(calls):
        return all(call.name == "add" and abs(call.arguments["a"]) <= 100
                   and abs(call.arguments["b"]) <= 100 for call in calls)

    agent = ToolAgent(model, ToolRegistry([Tool(add)]), tool_policy=allow_small_additions)
    conversation = RunnableWithMessageHistory(agent, InMemoryChatHistory(), max_turns=3)
    print(conversation.invoke({"session_id": "demo", "question": "12 加 30 等于多少？"}))
    print(conversation.invoke({"session_id": "demo", "question": "刚才的结果是多少？"}))


if __name__ == "__main__":
    main()
