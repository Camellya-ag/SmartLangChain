# 动手理解一个工具 Agent

本教程用离线模型演示一次工具调用：模型提出调用请求，Agent 执行工具，再把结果交还模型。先按 [README](README.md) 安装项目，然后将下面代码保存为 `first_agent.py` 并运行。

```python
from smartlangchain import (
    AssistantTurn, Tool, ToolAgent, ToolCall, ToolCallingModel, ToolRegistry,
)


def add(a: int, b: int) -> int:
    """计算两个整数的和。"""
    print(f"执行工具: {a} + {b}")
    return a + b


class DemoModel(ToolCallingModel):
    def complete(self, messages, tools):
        if messages[-1]["role"] == "tool":
            result = messages[-1]["content"]
            print(f"模型收到工具结果: {result}")
            return AssistantTurn(f"答案是 {result}")

        print(f"模型可用的工具: {tools[0]['function']['name']}")
        return AssistantTurn(None, (ToolCall("call-1", "add", '{"a": 12, "b": 30}'),))


registry = ToolRegistry([Tool(add)])
agent = ToolAgent(DemoModel(), registry, max_rounds=2, max_tool_calls=1)
print("最终回答:", agent.invoke("12 加 30 等于多少？"))
```

输出：

```text
模型可用的工具: add
执行工具: 12 + 30
模型收到工具结果: 42
最终回答: 答案是 42
```

整个过程分为四步：

1. `Tool` 根据函数的类型标注描述工具参数，`ToolRegistry` 注册该工具。
2. `DemoModel` 收到问题和工具描述，返回包含工具名与 JSON 参数的 `ToolCall`。
3. `ToolAgent` 校验并执行调用，将工具结果作为消息交回模型。
4. 模型返回最终文本，Agent 将其作为结果交给调用者。

`max_rounds=2` 限制模型最多调用两次；`max_tool_calls=1` 限制最多执行一次工具。本例中的模型始终返回预设调用，它不会理解问题或自行选择工具。真实模型可使用 `OpenAICompatibleToolModel`，具体配置见 [README](README.md)。

接下来可阅读 [工具 Agent 示例](examples/tool_agent.py)，了解如何增加执行策略和对话历史；该示例也可通过 `--real-model` 显式连接兼容服务，配置见 [README](README.md)。也可查看 [工具与 Agent 源码](ARCHITECTURE.md#阅读顺序)。

想把 Agent 与 RAG 中的检索器组合起来，可运行 [检索工具示例](examples/retrieval_tool_agent.py)：模型先请求 `search_docs`，Agent 将匹配片段和来源返回给模型。离线模型只回显检索结果；它并不自行推理或生成答案。也可配置聊天模型环境变量并加 `--real-model`，此时模型决定是否调用工具，检索到的资料会发送给模型服务。模型可能不调用工具，也可能引用错误，来源与回答需自行核对；检索资料不可信，提示词无法保证阻止其中的恶意指令。
