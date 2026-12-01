# smartLangChain

一个面向学习的轻量 Python 框架，用简洁代码实践 LangChain 的组件与组合思想。项目独立实现核心概念，并非 LangChain 官方项目，也不追求 API 兼容。运行时仅使用 Python 标准库。

## 已实现的组件

- **Runnable / Chain**：统一 `invoke`、顺序组合 `|`、批量调用和命名分支。
- **PromptTemplate**：从字典格式化提示词。
- **Chat Model**：离线测试模型和兼容 Chat Completions 的 HTTP 模型适配器。
- **Output Parser**：文本与 JSON 解析。
- **Document / TextSplitter / Retriever**：文档、重叠切分和中英文词项余弦检索。

这是教学性质的最小实现：命名分支顺序执行；检索基于词频，不是向量嵌入；目前没有流式、异步、持久化、工具调用、记忆或 Agent。不要把检索到的内容当成可信指令，生产使用前应自行处理鉴权、数据隔离和模型输出验证。

## 安装与快速开始

需要 Python 3.10 或更高版本。

```bash
git clone https://github.com/Camellya-ag/SmartLangChain.git
cd SmartLangChain
python -m pip install -e .
python examples/basic_rag.py
python -m unittest discover -s tests -v
```

不安装也可在仓库根目录使用 `PYTHONPATH=src` 运行示例和测试（Windows PowerShell：`$env:PYTHONPATH="src"`）。

```python
from smartlangchain import FakeChatModel, PromptTemplate, StringOutputParser

chain = PromptTemplate("用一句话解释{topic}") | FakeChatModel("链把多个步骤组合起来。") | StringOutputParser()
print(chain.invoke({"topic": "链"}))
```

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
