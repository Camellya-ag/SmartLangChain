# 架构导读

smartLangChain 用少量 Python 标准库代码展示 LLM 应用常见组件及组合方式。它是独立的教学实现，不要求与 LangChain API 兼容。

## 从一条链开始

在 [基础示例](examples/basic_rag.py) 中，文档先被切分并交给检索器建索引；每次提问再经过下面的流程：

```text
问题 ──┬──> 原始问题 ─────────────────┐
       └──> 检索器 ──> 文档文本 ──────┤
                                     ↓
                              提示模板 → 模型 → 输出解析
```

`RunnableParallel` 生成问题与上下文两个字段；`|` 将输出传入下一组件。各组件的 `invoke` 接收一个输入并返回一个结果，异步调用使用 `ainvoke`。流式调用由组件各自实现：没有逐块能力的组件可以返回完整结果；默认中间步骤会先缓冲上游文本。详见 [core.py](src/smartlangchain/core.py) 和 [README](README.md) 中的异步说明。

可跟随 [Runnable 与链入门教程](FIRST_CHAIN.md) 运行组合、分支和路由示例，并查看各步骤输出。

## 阅读顺序

| 关注点 | 源码入口 | 可运行示例 |
| --- | --- | --- |
| 组合与执行 | [core.py](src/smartlangchain/core.py)：`Runnable`、`Chain`、`RunnableParallel` | [basic_rag.py](examples/basic_rag.py) |
| 提示和消息 | [prompts.py](src/smartlangchain/prompts.py)、[messages.py](src/smartlangchain/messages.py) | [conversation.py](examples/conversation.py) |
| 文档与检索 | [documents.py](src/smartlangchain/documents.py)、[retrievers.py](src/smartlangchain/retrievers.py)、[vectorstores.py](src/smartlangchain/vectorstores.py) | [retrieval_qa.py](examples/retrieval_qa.py) |
| RAG 组合 | [chains.py](src/smartlangchain/chains.py)：`RetrievalQA`、`ConversationalRetrievalQA` | [conversational_rag.py](examples/conversational_rag.py) |
| 对话历史 | [memory.py](src/smartlangchain/memory.py)：`RunnableWithMessageHistory` | [conversation.py](examples/conversation.py) |
| 工具与 Agent | [tools.py](src/smartlangchain/tools.py)、[agents.py](src/smartlangchain/agents.py) | [tool_agent.py](examples/tool_agent.py) |

## 多轮问答的数据流

`RunnableWithMessageHistory` 根据会话 ID 加载历史，并向内部链注入消息；`ConversationalRetrievalQA` 可在已有历史时改写追问，再通过 `RetrievalQA` 检索和生成答案。成功后，记忆包装器保存原问题和回答；检索到的文档作为来源返回，不写入聊天历史。

多轮问答的流式事件依次提供检索问题、来源和回答分块，成功保存后才返回结束事件。使用者提前退出时应关闭流；具体同步和异步接口见 [README](README.md) 中的检索问答说明和 [异步示例](examples/async_streaming_rag.py)。

## 模型与扩展边界

离线示例使用 `FakeChatModel` 或自定义假模型；需要真实服务时，可配置 [models.py](src/smartlangchain/models.py) 中的兼容 Chat Completions 适配器。`HashEmbeddings` 是基于词项的离线演示，不提供语义理解；可实现 [embeddings.py](src/smartlangchain/embeddings.py) 的接口来替换它。`ToolAgent` 是有限轮次的工具循环，运行已注册的工具前可配置策略。

项目旨在让流程容易阅读和替换。内存索引、简单分词和基础 Agent 均有明确限制；各组件的参数、失败行为及示例请查阅 [README](README.md)。

要动手替换组件，可从 [自定义组件教程](CUSTOM_COMPONENTS.md) 开始，了解检索器如何接收问题并返回文档，再接入 `RetrievalQA`。
