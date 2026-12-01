"""Use an async tool with an offline tool-calling model."""
import asyncio

from smartlangchain import AssistantTurn, AsyncTool, ToolAgent, ToolCall, ToolCallingModel, ToolRegistry


async def total(values: list[int]) -> int:
    await asyncio.sleep(0)
    return sum(values)


class DemoModel(ToolCallingModel):
    def complete(self, messages, tools):
        if messages[-1]["role"] == "tool":
            return AssistantTurn("计算结果：" + messages[-1]["content"])
        return AssistantTurn(None, (ToolCall("call-1", "total", '{"values":[2,3,4]}'),))


async def main():
    agent = ToolAgent(DemoModel(), ToolRegistry([AsyncTool(total)]))
    print(await agent.ainvoke("计算 2、3、4 的和"))


if __name__ == "__main__":
    asyncio.run(main())
