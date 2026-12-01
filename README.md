# smartLangChain

一个面向学习的轻量 Python 框架，用简洁代码实践 LangChain 的组件与组合思想。项目独立实现核心概念，并非 LangChain 官方项目，也不追求 API 兼容。运行时仅使用 Python 标准库。

## 已实现的组件

- **Runnable / Chain**：统一 `invoke`、顺序组合 `|`、批量调用和命名分支。
- **PromptTemplate / ChatPromptTemplate**：从字典格式化文本或带角色的聊天消息，支持插入已有历史。
- **Message / Chat Model**：统一的系统、用户和助手文本消息；离线测试模型和兼容 Chat Completions 的 HTTP 模型适配器。
- **Output Parser**：文本与 JSON 解析。
- **Document / TextSplitter / Retriever**：文档、重叠切分和中英文词项余弦检索。
- **ChatHistoryStore / RunnableWithMessageHistory**：按会话保存已完成的对话轮次，并向聊天提示注入历史。

这是教学性质的最小实现：命名分支顺序执行；检索基于词频，不是向量嵌入；目前没有流式、异步、持久化、工具调用或 Agent。不要把检索到的内容当成可信指令，生产使用前应自行处理鉴权、数据隔离和模型输出验证。

## 安装与快速开始

需要 Python 3.10 或更高版本。

```bash
git clone https://github.com/Camellya-ag/SmartLangChain.git
cd SmartLangChain
python -m pip install -e .
python examples/basic_rag.py
python examples/conversation.py
python -m unittest discover -s tests -v
```

不安装也可在仓库根目录使用 `PYTHONPATH=src` 运行示例和测试（Windows PowerShell：`$env:PYTHONPATH="src"`）。

```python
from smartlangchain import FakeChatModel, PromptTemplate, StringOutputParser

chain = PromptTemplate("用一句话解释{topic}") | FakeChatModel("链把多个步骤组合起来。") | StringOutputParser()
print(chain.invoke({"topic": "链"}))
```

聊天提示可以显式传入历史，模型也仍然接受普通字符串：

```python
from smartlangchain import ChatPromptTemplate, FakeChatModel, Message, MessagesPlaceholder

prompt = ChatPromptTemplate([
    ("system", "你是一名{role}"),
    MessagesPlaceholder("history"),
    ("user", "{question}"),
])
chain = prompt | FakeChatModel("链将组件连接起来。")
answer = chain.invoke({
    "role": "编程助手",
    "history": [Message("user", "你好"), Message("assistant", "你好！")],
    "question": "什么是链？",
})
print(answer)
```

模板本身不会自动存储历史。需要自动管理时，可用包装器：

```python
from smartlangchain import InMemoryChatHistory, RunnableWithMessageHistory

store = InMemoryChatHistory()
conversation = RunnableWithMessageHistory(chain, store, max_turns=3)
conversation.invoke({"session_id": "alice", "role": "编程助手", "question": "你好"})
conversation.invoke({"session_id": "alice", "role": "编程助手", "question": "继续"})
store.get_messages("alice")  # 返回副本，不含系统提示
store.clear("alice")         # 只清除该会话
```

`session_id` 由调用方提供并负责隔离；`history` 由包装器注入，不应同时传入。包装器仅在链成功返回字符串时保存一对用户和助手消息；链抛错或返回其他类型时不会记录该轮。`max_turns` 限制传入模型的历史轮数，不删除存储内容；省略时传入全部历史。内存存储在进程退出后丢失，不支持并发访问。自定义存储可实现 `ChatHistoryStore`；其 `append_turn` 应原子地保存两个消息。请勿在不可信用户之间共享会话 ID，真实服务还需自行控制存储大小、访问权限及隐私。

`examples/basic_rag.py` 展示切分、检索、组合提示和模型调用。默认假模型不会生成真正的回答，但可离线验证流程。若使用兼容服务，在可信环境配置环境变量后运行同一示例：

```bash
export SMARTLANGCHAIN_API_KEY="your-key"
export SMARTLANGCHAIN_BASE_URL="https://your-provider.example/v1"
export SMARTLANGCHAIN_MODEL="your-model"
python examples/basic_rag.py
```

PowerShell 使用 `$env:SMARTLANGCHAIN_API_KEY="your-key"` 等语法设置变量。`base_url` 应指向服务的 API 前缀，适配器会追加 `/chat/completions`；文档和问题会发送至该服务。使用可信 HTTPS 端点，除本地服务外避免明文 HTTP。不要提交密钥或 `.env` 文件。模型连接需自行提供可用服务；本项目不保证不同供应商的完整兼容性。

## 开发和贡献

欢迎通过 Issue 讨论设计或提交 Pull Request。请先运行上述测试，补充必要测试并保持示例和文档一致。具体许可见 [LICENSE](LICENSE)。

## 后续方向

项目将逐步探索持久化记忆、异步与流式执行、可扩展检索、工具调用和 Agent；这些是规划，当前版本尚未实现。
