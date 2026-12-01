# smartLangChain

一个面向学习的轻量 Python 框架，用简洁代码实践 LangChain 的组件与组合思想。项目独立实现核心概念，并非 LangChain 官方项目，也不追求 API 兼容。运行时仅使用 Python 标准库。

当前版本的能力和限制见 [更新记录](CHANGELOG.md)。

## 已实现的组件

- **Runnable / Chain**：统一同步、异步和流式调用、顺序组合 `|`、批量调用和命名分支；支持自定义异步流组件的链式组合。
- **RunnableBranch / RunnableAssign / RunnablePassthrough**：条件路由、计算并追加字典字段、原样传递数据。
- **RunnableWithRetry**：为指定异常配置有限次数的重试和退避。
- **RunnableWithFallbacks**：在指定异常发生时依次尝试备用组件。
- **PromptTemplate / ChatPromptTemplate / FewShotPromptTemplate**：格式化文本、聊天消息和少样本示例。
- **SimilarityExampleSelector / MMRExampleSelector**：根据向量相似度选择少样本示例，并可兼顾示例多样性。
- **Message / Chat Model**：统一的系统、用户和助手文本消息；离线测试模型和兼容 Chat Completions 的 HTTP 模型适配器。
- **Output Parser**：文本、JSON 解析，以及基础字段类型的结构化输出校验。
- **Document / TextSplitter / BoundaryTextSplitter / Retriever**：文档、固定长度或边界优先重叠切分，以及中英文词项余弦和 BM25 检索。
- **EnsembleRetriever**：按加权倒数排名融合多个检索器的结果。
- **InMemoryHybridIndex**：组合 BM25 和向量检索，并协调两种索引的来源更新。
- **MultiQueryRetriever**：将一个问题扩展为多个查询，并交替合并检索结果。
- **RerankingRetriever**：使用自定义评分器对召回文档重新排序。
- **RetrievalEvaluator**：使用标注文档 ID 的查询集计算检索指标。
- **TextLoader / DirectoryLoader / CSVLoader / JSONLinesLoader**：读取本地文本、Markdown、CSV 和 JSON Lines，保留来源元数据。
- **Embeddings / InMemoryVectorStore**：可替换的向量化接口、兼容 Embeddings API 的 HTTP 适配器、内存余弦检索和离线哈希示例。
- **CachedEmbeddings**：按模型命名空间使用内存或 SQLite 缓存文档和查询向量，减少重复计算。
- **ChatHistoryStore / RunnableWithMessageHistory**：使用进程内或 SQLite 存储按会话保存已完成的对话轮次，并向聊天提示注入历史。
- **Tool / AsyncTool / ToolRegistry**：把带类型标注的同步或异步函数封装为工具，校验参数并显式分发调用。
- **ToolAgent**：有模型调用轮数和工具调用次数限制的基本工具循环，支持兼容 Chat Completions 的模型接口。
- **TracedRunnable**：可选的执行生命周期事件，覆盖同步、异步及其流式调用。
- **RetrievalQA / ConversationalRetrievalQA**：组合检索器、提示词和模型，支持返回参考文档与多轮追问改写。
- **MapReduceDocuments**：逐篇处理文档，再将结果汇总，支持受限并发的异步映射。

这是教学性质的最小实现：同步命名分支顺序执行；内置哈希向量只反映词项而非语义；Agent 是基础工具循环，当前没有流式工具调用或人工审批机制。不要把检索到的内容当成可信指令，生产使用前应自行处理鉴权、数据隔离和模型输出验证。

## 安装与快速开始

需要 Python 3.10 或更高版本。

```bash
git clone https://github.com/Camellya-ag/SmartLangChain.git
cd SmartLangChain
python -m pip install -e .
python examples/basic_rag.py
```

默认示例无需 API 密钥或网络，使用固定回复展示文档检索与链式组合；即使环境变量已配置，也只在显式传入 `--real-model` 时请求模型服务。建议按以下顺序学习：

先阅读 [架构导读](ARCHITECTURE.md) 了解组件之间如何传递数据，再跟随 [Runnable 与链入门教程](FIRST_CHAIN.md) 学习组合、分支和路由。[RAG 入门教程](FIRST_RAG.md) 展示切分、检索和提示词的中间结果，[Agent 入门教程](FIRST_AGENT.md) 则讲解模型与工具的交互过程。

| 目标 | 示例 | 核心概念 |
| --- | --- | --- |
| 组合基础链 | `examples/basic_rag.py` | 文档切分、检索、提示词、模型和输出解析 |
| 搭建带来源的问答 | `examples/retrieval_qa.py` | 词项或向量检索、检索问答及来源文档 |
| 保存多轮对话 | `examples/conversation.py` | 消息历史与会话隔离 |
| 让模型调用工具 | `examples/tool_agent.py` | 工具注册、工具循环和执行策略 |
| 学习异步和流式输出 | `examples/async_streaming_rag.py` | 异步事件、分块输出与记忆 |

运行其他离线示例或测试：

```bash
python examples/conversation.py
python examples/fake_sequence.py
python examples/few_shot.py
python examples/few_shot_selected.py
python examples/few_shot_similarity.py
python examples/tools.py
python examples/vector_rag.py
python examples/local_documents.py
python examples/async_chain.py
python examples/async_streaming.py
python examples/async_streaming_rag.py
python examples/async_tool_agent.py
python examples/tool_agent.py
python examples/streaming.py
python examples/streaming_memory.py
python examples/tracing.py
python examples/tracing_agent.py
python examples/retrieval_qa.py
python examples/conversational_rag.py
python examples/hybrid_retrieval.py
python examples/hybrid_index.py
python examples/multi_query.py
python examples/reranking.py
python examples/map_reduce.py
python examples/async_map_reduce.py
python examples/csv_retrieval.py
python examples/jsonlines_retrieval.py
python examples/lazy_index.py
python examples/evaluate_retrieval.py
python examples/embedding_cache.py
python examples/sqlite_embedding_cache.py
python examples/routing.py
python examples/structured_output.py
python examples/retry.py
python examples/streaming_rag.py
python examples/conversational_streaming_rag.py
python -m unittest discover -s tests -v
```

不安装也可在仓库根目录使用 `PYTHONPATH=src` 运行示例和测试（Windows PowerShell：`$env:PYTHONPATH="src"`）。运行 `python scripts/run_examples.py` 可依次运行所有示例的离线模式；脚本会在子进程中临时移除模型服务配置，不会修改当前环境。

```python
from smartlangchain import FakeChatModel, PromptTemplate, StringOutputParser

chain = PromptTemplate("用一句话解释{topic}") | FakeChatModel("链把多个步骤组合起来。") | StringOutputParser()
print(chain.invoke({"topic": "链"}))
```

`FakeChatModel` 用于离线演示，可接收固定字符串或返回字符串的同步函数；它校验输入消息和输出类型，不会调用真实模型。原生异步函数可通过 `AsyncRunnableLambda` 接入链。

多轮离线测试也可使用 `FakeSequenceChatModel(["第一条回复", "第二条回复"])`：每次调用按顺序消费一条回复，默认耗尽后报错；可设置 `repeat=True` 循环，或调用 `reset()` 从头开始。回复序列由模型实例共享，并非按会话隔离；并发调用会安全地分配回复，但各请求获得回复的先后次序取决于调度。其 `stream` 每次只返回一个完整字符串，异步调用仍在线程中执行。离线示例见 `examples/fake_sequence.py`。

条件分支和字段赋值可以按输入选择处理流程：

```python
from smartlangchain import RunnableAssign, RunnableBranch

route = RunnableBranch([(lambda x: "检索" in x["question"], lambda _: "检索流程")],
                       default=lambda _: "普通流程")
pipeline = RunnableAssign({"route": route})
print(pipeline.invoke({"question": "如何检索文档？"}))
```

分支按顺序检查并执行第一个为 `True` 的条件，否则执行默认分支；条件必须返回布尔值。赋值组件保留原字段，拒绝覆盖已有键；各计算函数应将输入视为只读。同步字段计算依次执行，异步字段计算并发执行；计算失败不会返回结果，但已发生的函数副作用不会回滚。`RunnablePassthrough` 原样传递数据，也可在流式链中逐块透传。

可对明确可重试的步骤配置重试：

```python
from smartlangchain import RunnableLambda, RunnableWithRetry

operation = RunnableWithRetry(RunnableLambda(fetch_data), retry_exceptions=(TimeoutError,),
                              max_attempts=3, initial_delay=0.5, backoff=2, max_delay=5)
result = operation.invoke("query")
```

`fetch_data` 需由应用提供。`max_attempts` 包含首次调用；只有明确列出的异常才会重试，等待时间按配置增长。默认不使用随机抖动；设置 `jitter=True` 后，每次从零到当前退避上限之间均匀选择等待时间，退避上限仍按配置增长。同步、异步及其流式调用均支持；流式调用一旦输出任何分块，后续错误会直接抛出，避免重复输出。**重试可能重复产生网络请求、费用或副作用**，只应包装可安全重复的操作；特别是不要直接重试包含写入工具的 Agent 或整个记忆链。

需要切换备用组件时，可组合 `RunnableWithFallbacks(primary, [secondary], exceptions=(TimeoutError,))`。它按顺序调用主组件和备用组件，只有指定异常才触发切换；全部失败时抛出最后一个异常。同步、异步及其流式调用均支持，流一旦输出分块就不再切换；正常结束的空流也视为成功。所有组件接收同一输入对象，调用方需确保输入可重用；失败操作已经发生的副作用不会撤销。

HTTP 模型和嵌入适配器提供可区分的异常：`APIConnectionError` 表示网络或超时，`APIRateLimitError` 表示 HTTP 429，`APIServerError` 表示 5xx，`APIAuthenticationError` 表示 401/403，其他 HTTP 错误使用 `APIHTTPError`。它们都继承 `APIError` 和 `RuntimeError`；HTTP 错误可通过 `status_code` 查看状态码，通过 `retry_after` 查看服务端建议的等待秒数（无效或缺失时为 `None`）。可针对可重试操作显式选择 `(APIConnectionError, APIRateLimitError, APIServerError)`，不要把鉴权错误当作暂时性故障。异常的原始原因可能包含网络信息，记录异常堆栈时请注意脱敏。

为 `RunnableWithRetry` 设置 `respect_retry_after=True` 可选择遵循 HTTP 的 `Retry-After` 秒数或日期：实际等待取退避时间（启用抖动时为抽样后的时间）和服务端建议中的较大值；若建议超过 `max_delay`，则直接抛出原异常，不提前重试。当服务端等待时间更长时，多个请求仍可能同时重试。默认关闭该选项；无效响应头按普通退避处理。日期形式依赖本机时钟，且仍需自行决定哪些操作可以安全重试。

模型需要返回固定字段时，可使用结构化输出解析器：

```python
from smartlangchain import FakeChatModel, PromptTemplate, StructuredOutputParser

parser = StructuredOutputParser({"name": str, "tags": list[str], "ready": bool}, optional=("tags",))
prompt = PromptTemplate("提取：{text}\n{instructions}").partial(instructions=parser.format_instructions())
chain = prompt | FakeChatModel('{"name":"检索","ready":true}') | parser
result = chain.invoke({"text": "检索已就绪"})
print(result["name"])
```

解析器要求完整 JSON 对象，支持 `str`、`int`、`float`、`bool` 和这些基础类型的列表（如 `list[str]`）；拒绝重复键、额外字段、类型不符和非有限数字，失败时抛出 `OutputParserError`。可选字段允许缺省，但不允许用 `null` 代替；列表可以为空，每个元素都须符合声明的类型。数值字段 `float` 同时接受 JSON 整数和浮点数，不会自动把字符串转换为数字。流式链会先缓冲完整文本再解析；生成提示不保证模型一定遵循格式，也不验证内容真实性或业务约束。普通 `JsonOutputParser` 仍保留原有行为。

嵌套对象可由子解析器描述，对象列表使用包含一个子解析器的列表：

```python
reference = StructuredOutputParser({"title": str, "page": int}, optional=("page",))
parser = StructuredOutputParser({"answer": str, "references": [reference]})
result = parser.invoke('{"answer":"示例","references":[{"title":"指南"}]}')
```

子解析器各自定义必填和可选字段，并生成嵌套 JSON Schema；多层列表目前不支持。

文本和聊天模板均支持 `.partial(name=value)` 预绑定变量，返回新模板，可多次绑定不同变量；调用时仍需提供其余变量，不能覆盖已绑定值。绑定值按引用保存，包含列表等可变对象时由调用方负责避免意外修改；`MessagesPlaceholder` 也可以预绑定消息列表。

`FewShotPromptTemplate` 可将固定示例放在当前问题之前：

```python
from smartlangchain import FewShotPromptTemplate, PromptTemplate

prompt = FewShotPromptTemplate(
    PromptTemplate("问题：{question}\n回答：{answer}"),
    [{"question": "什么是链？", "answer": "多个组件的组合。"}],
    prefix="请简短回答：", suffix="问题：{question}\n回答：",
)
print(prompt.invoke({"question": "什么是检索器？"}))
```

示例模板只接收每条示例的字段；前缀和后缀使用调用时的输入字段。示例在创建时复制，每次格式化前再次复制，避免修改外部数据；`.partial()` 同样可预绑定前缀或后缀变量。也可以不传 `examples`，改用 `example_selector=` 指定接收当前输入字典并返回示例字典列表的函数或 Runnable；固定示例与选择器只能二选一。选择器收到输入副本，选出的示例也会复制，输入和示例需支持深拷贝。异步调用支持异步选择器，并按顺序渲染示例；示例数量和提示长度由调用方控制。离线示例见 `examples/few_shot.py` 和 `examples/few_shot_selected.py`。

也可根据当前输入的相似度自动选择示例：

```python
from smartlangchain import FewShotPromptTemplate, HashEmbeddings, PromptTemplate, SimilarityExampleSelector

selector = SimilarityExampleSelector(
    HashEmbeddings(),
    [{"question": "search documents", "answer": "Use a retriever."},
     {"question": "compose functions", "answer": "Use a chain."}],
    input_keys=("question",), k=1,
)
prompt = FewShotPromptTemplate(
    PromptTemplate("Q: {question}\nA: {answer}"),
    example_selector=selector, suffix="Q: {question}\nA:",
)
print(prompt.invoke({"question": "search documents"}))
selector.add_examples([{"question": "format prompts", "answer": "Use a prompt template."}])
```

`input_keys` 指定示例和输入中用于检索的字符串字段；`k` 控制返回数量，可用 `min_score` 设置余弦相似度下限。示例及结果会深拷贝；新增批次校验或向量化失败时不会写入该批次。索引保存在内存中，嵌入模型在索引和查询时须保持一致；请避免同时读取和修改选择器。异步调用通过线程运行同步检索。`HashEmbeddings` 是离线词项演示，不提供语义理解，部分输入可能生成零向量；远程嵌入服务会收到用于检索的字段。完整离线示例见 `examples/few_shot_similarity.py`。

如果候选示例有很多近似内容，可以使用 `MMRExampleSelector` 在相关性和多样性之间取舍：

```python
from smartlangchain import HashEmbeddings, MMRExampleSelector

selector = MMRExampleSelector(
    HashEmbeddings(),
    [{"question": "search documents", "answer": "Use a retriever."},
     {"question": "search files", "answer": "Load and retrieve files."},
     {"question": "compose functions", "answer": "Use a chain."}],
    input_keys=("question",), k=2, fetch_k=3, lambda_mult=0.3,
)
print(selector.invoke({"question": "search documents"}))
```

该选择器也可传入 `FewShotPromptTemplate(example_selector=selector)`，并支持 `add_examples`。它先按查询相似度取得最多 `fetch_k` 个候选（必须不小于 `k`），再从中选择最多 `k` 个示例；`min_score` 在选择前过滤候选。第一条总是最相关的候选，后续选择兼顾查询相关性和与已选示例的差异：`lambda_mult` 越接近 1 越重视相关性，越接近 0 越重视多样性。它仍依赖嵌入质量，不能保证语义多样性，也不限制提示长度。

异步链可以混合同步组件与原生 async 函数：

```python
import asyncio
from smartlangchain import AsyncRunnableLambda, PromptTemplate

async def model(prompt):
    return "收到：" + prompt

async def main():
    chain = PromptTemplate("介绍{topic}") | AsyncRunnableLambda(model)
    print(await chain.ainvoke({"topic": "链"}))
    print(await chain.abatch([{"topic": "链"}, {"topic": "检索"}], max_concurrency=2))

asyncio.run(main())
```

默认 `ainvoke` 会将同步组件放入工作线程，避免阻塞事件循环，并非把 HTTP 客户端改为原生异步；`Chain` 按步骤顺序执行，`RunnableParallel.ainvoke` 并发执行分支，`abatch` 默认最多并发 5 项且结果保持输入顺序。失败或取消时会取消其他异步任务，但无法强行停止已在线程中运行的同步函数。并发共享的组件和状态需由调用方确保线程安全；尤其不要并发调用同一会话的记忆链。`RunnableWithMessageHistory.ainvoke` 可包装原生异步链，存储读写仍在线程中运行；在模型完成前取消不会保存该轮，但若取消时存储写入已开始，写入可能仍会完成。异步函数或带异步 `__call__` 的对象需显式使用 `AsyncRunnableLambda`，不能用同步 `invoke` 调用；如果包装的函数意外返回未等待对象，组件会抛出 `TypeError`。

自定义组件可实现 `async def astream(self, value)` 逐块输出，并用 `async for` 消费链的 `astream`；离线示例见 `examples/async_streaming.py`。`StringOutputParser` 和 `RunnablePassthrough` 逐块传递；其他组件默认先缓冲全部输入，多块输入仅支持拼接字符串，空流不会调用下游。之后调用组件的 `astream`，其默认实现通过 `ainvoke` 返回一个完整结果。`RunnableWithRetry` 和 `RunnableWithFallbacks` 会透传其内部组件的异步流。提前退出时应显式调用 `await stream.aclose()`（或使用 `contextlib.aclosing`）；关闭、失败和取消会向上游传递。取消无法强制停止已在线程中运行的同步工作。

`RunnableBranch` 会异步判断条件，再透传所选分支的异步流；`TracedRunnable` 也保留分块，并用 `astream` 或 `atransform` 作为追踪事件的操作名。异步流正常完成、失败或提前关闭时分别报告 `end`、`error` 或 `cancelled`。

兼容 Chat Completions 的模型可通过同步流式接口逐段输出：

```python
from contextlib import closing
from smartlangchain import OpenAICompatibleChatModel, PromptTemplate, StringOutputParser

model = OpenAICompatibleChatModel(model="your-model", api_key="your-key", base_url="https://your-provider.example/v1")
chain = PromptTemplate("介绍{topic}") | model | StringOutputParser()
with closing(chain.stream({"topic": "流式输出"})) as chunks:
    for chunk in chunks:
        print(chunk, end="", flush=True)
```

请通过环境变量或其他安全方式提供真实密钥。该适配器解析文本型 Chat Completions SSE（LF/CRLF），要求正常结束标记；出错或截断时可能已经输出部分文本，随后会抛出异常。提前退出时应关闭迭代器以释放连接。`model.astream(...)` 也能逐块输出：它在线程中读取同步 HTTP 流，不会阻塞事件循环；取消时正在进行的阻塞读取无法立即停止，读取返回或超时后连接才会关闭。默认组件会缓冲上游数据后再执行，`StringOutputParser` 则逐块透传；JSON 解析器和 Agent 不提供逐块输出。该模型适配器尚不支持原生异步网络流或流式工具调用；其他供应商的兼容性需实测。无需网络的演示见 `examples/streaming.py`。

可按需包装要观察的组件，不改变原链接口：

```python
from smartlangchain import FakeChatModel, PromptTemplate, TracedRunnable

def observe(event):
    print(event.name, event.phase, event.elapsed_seconds)

prompt = TracedRunnable(PromptTemplate("解释{topic}"), observe, name="prompt")
model = TracedRunnable(FakeChatModel("链将步骤组合起来。"), observe, name="model")
print((prompt | model).invoke({"topic": "链"}))
```

事件包含运行 ID、名称、操作、阶段与耗时；失败时只记录异常类型，不记录输入、输出或异常消息。每个显式包装的组件独立产生事件，不自动建立父子关系。回调必须是同步函数，应避免阻塞并自行处理并发；回调抛出普通异常会发出不含异常消息的警告，不中断原操作。流被提前关闭会标记为取消；异步调用取消后，已在线程中运行的同步操作可能仍会继续。

对于工具 Agent，可用 `TracedToolCallingModel(model, observe)` 包装模型、用 `TracedToolRegistry(registry, observe)` 包装注册表，再将它们传给 `ToolAgent`。每次模型请求和已分发工具调用会分别生成开始、结束、错误或取消事件；工具事件名称包含注册的工具名，但事件不包含提示词、参数、结果或异常消息。参数验证和执行策略发生在工具分发之前，不产生工具执行事件。回调与上述追踪使用相同规则，事件之间不自动建立父子关系；离线示例见 `examples/tracing_agent.py`。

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

模板本身不会自动存储历史。手动传入历史时，可以使用 `MessagesPlaceholder("history", optional=True)`：第一轮可省略 `history`，后续传入 `Message` 列表；显式传入 `None` 或其他类型仍会报错。默认 `optional=False`，缺少历史字段会报错。

需要自动管理历史时，可用包装器：

```python
from smartlangchain import InMemoryChatHistory, RunnableWithMessageHistory

store = InMemoryChatHistory()
conversation = RunnableWithMessageHistory(chain, store, max_turns=3)
conversation.invoke({"session_id": "alice", "role": "编程助手", "question": "你好"})
conversation.invoke({"session_id": "alice", "role": "编程助手", "question": "继续"})
store.get_messages("alice")  # 返回副本，不含系统提示
store.clear("alice")         # 只清除该会话
```

`max_turns` 限制传入链的历史轮数，不删除存储内容；SQLite 存储会直接查询最近的指定轮次。也可通过 `store.get_recent_messages(session_id, max_turns)` 读取最近轮次，结果按时间先后排列；自定义 `ChatHistoryStore` 默认读取全部消息后截取，可覆盖该方法以优化读取。

`session_id` 由调用方提供并负责隔离；`history` 由包装器注入，不应同时传入。包装器仅在链成功返回字符串时保存一对用户和助手消息；若链返回字典，可指定 `output_key` 从中选择要保存的字符串，完整结果仍会返回。链出错或答案不是字符串时不会记录该轮。`max_turns` 限制传入模型的历史轮数，不删除存储内容；省略时传入全部历史。内存存储在进程退出后丢失，不支持并发访问。自定义存储可实现 `ChatHistoryStore`；其 `append_turn` 应原子地保存两个消息。请勿在不可信用户之间共享会话 ID，真实服务还需自行控制存储大小、访问权限及隐私。

记忆包装器支持同步和异步文本流：分别使用 `with closing(conversation.stream({...}))` 和 `async with aclosing(conversation.astream({...}))`，并完整遍历返回的流。只有上游流正常结束且保存成功后，该轮完整文本才写入历史；提前关闭、流中断或出现非文本分块时不保存。保存发生在最后一个文本块之后，调用方必须继续迭代直到结束才能触发保存；存储失败也可能发生在部分或全部文本已显示之后。异步版本在线程中读写存储，如果取消时写入已经开始，写入可能仍会完成。完整回答会暂存在内存中；配置 `output_key` 的结构化输出目前不支持流式记忆。同步离线示例见 `examples/streaming_memory.py`。

要在进程退出后保留对话，可将存储替换为 SQLite（路径的父目录须已存在）：

```python
from smartlangchain import SQLiteChatHistory, RunnableWithMessageHistory

store = SQLiteChatHistory("conversation.sqlite3")
conversation = RunnableWithMessageHistory(chain, store, max_turns=3)
conversation.invoke({"session_id": "alice", "role": "编程助手", "question": "你好"})
# 重新创建 SQLiteChatHistory 并使用相同路径和 session_id 后可读取之前的历史。
```

每一轮作为一条数据库记录原子写入；操作使用独立数据库连接。并发请求虽然不会写出半轮消息，但同一会话的并发请求可能读取相同的旧历史，因此如需严格顺序，调用方应按会话串行化整个调用。`clear` 删除数据库记录，但不保证物理擦除磁盘内容；数据库包含明文对话，请自行保护文件和备份。存储错误会向调用方抛出。`:memory:` 和 SQLite URI 不受支持，请用 `InMemoryChatHistory` 进行临时存储。

工具可以独立调用，也可以显式通过注册表分发：

```python
from smartlangchain import Tool, ToolRegistry

def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b

registry = ToolRegistry([Tool(add)])
print(registry.schemas())  # 可用于构造函数工具描述
print(registry.invoke({"name": "add", "arguments": {"a": 2, "b": 3}}))  # 5
```

工具支持 `str`、`int`、`float`、`bool` 和这些基础类型的列表（如 `list[str]`），参数须具名；缺失、额外或类型错误的参数会在执行前报错。列表参数及默认列表会在执行前复制，避免工具修改调用方数据或共享默认值。工具自身的异常会向上传播。工具函数在当前进程以调用方权限运行，不提供沙箱。注册表只分发显式注册的工具。

原生异步函数可使用 `AsyncTool`，通过 `await registry.ainvoke({...})` 或 `await agent.ainvoke(...)` 调用；同一注册表可混合同步和异步工具。同步 Agent 遇到包含异步工具的批次会在执行该批任何工具之前报错。异步 Agent 顺序等待工具，原生异步工具的取消行为由其自身实现；同步工具仍在线程中运行。

带类型标注的可调用对象也可作为工具；异步 `__call__` 使用 `AsyncTool`。工具必须返回已完成的结果，若同步函数意外返回协程、等待对象或生成器，会抛出 `TypeError`；已有的工具副作用不会回滚。

`ToolAgent` 可连接兼容 Chat Completions 工具调用的服务：

```python
import os
from smartlangchain import OpenAICompatibleToolModel, ToolAgent

model = OpenAICompatibleToolModel(
    model=os.environ["SMARTLANGCHAIN_MODEL"],
    api_key=os.environ["SMARTLANGCHAIN_API_KEY"],
    base_url=os.environ["SMARTLANGCHAIN_BASE_URL"],
)
agent = ToolAgent(model, registry, max_rounds=5, max_tool_calls=10)
print(agent.invoke("2 加 3 等于多少？"))
```

模型生成工具调用后，Agent 会校验同一批次的名称与参数，再顺序执行已注册工具并把结果发回模型。`max_rounds` 限制模型请求次数，`max_tool_calls` 限制工具调用总数；最后一轮如果仍要求工具调用会直接报错。默认情况下，工具函数异常或返回结果无法序列化时会中止，已执行的工具副作用不会回滚，也不会自动重试。**调用 Agent 即允许其自动执行注册工具**，只注册可信、适合自动执行的工具；真实服务兼容性需自行验证。

可选的 `tool_error_handler(request, error)` 可将工具执行时的异常转换为字符串，作为该工具的结果返回模型，再继续执行本批剩余工具。回调接收只读、含默认值的工具请求和原始异常；例如 `ToolAgent(model, registry, tool_error_handler=lambda request, error: "工具暂不可用")`。请只返回适合发送给模型的信息；不配置时异常照常传播。参数校验、策略拒绝、结果序列化及处理回调自身的错误仍会中止；已产生的副作用不会回滚，同步调用和异步调用均适用。

需要限制执行时，可传入同步 `tool_policy` 回调：

```python
def allow_small_additions(calls):
    return all(call.name == "add" and abs(call.arguments["a"]) <= 100
               and abs(call.arguments["b"]) <= 100 for call in calls)

agent = ToolAgent(model, registry, tool_policy=allow_small_additions)
```

回调在整批工具名称和参数验证完成后、任何工具执行前被调用一次；收到只读参数（包含函数的默认值，列表以元组呈现），必须明确返回 `True` 才会执行整批，返回 `False` 会抛出 `ToolExecutionDenied`。非布尔结果或回调异常会中止执行。此接口提供同步程序决策，不提供可恢复的人工审批或沙箱；先前批次已经发生的副作用不会回滚。

`ToolAgent.ainvoke` 会在模型、策略和各工具调用之间等待；取消在等待时生效后，不会继续调度后续工具。默认模型、同步策略和同步工具在工作线程中运行，已经提交或正在运行的同步调用无法被强行停止，仍可能产生副作用；取消不是事务回滚。自定义 `ToolCallingModel` 可实现原生异步 `acomplete`，但必须自行保证取消语义。

Agent 可使用现有会话记忆包装器保存多轮对话：

```python
from smartlangchain import InMemoryChatHistory, RunnableWithMessageHistory

conversation = RunnableWithMessageHistory(agent, InMemoryChatHistory(), max_turns=3)
conversation.invoke({"session_id": "alice", "question": "2 加 3 等于多少？"})
conversation.invoke({"session_id": "alice", "question": "刚才的结果是什么？"})
```

记忆仅保存用户问题和最终回答，**不保存中间工具请求和工具结果**；失败时不会添加对话轮次，但已发生的工具副作用仍存在。也可直接向 Agent 传入包含 `question` 和 `history`（用户、助手消息列表）的字典；系统提示只能通过 Agent 的 `system_prompt` 提供。完整离线演示见 `examples/tool_agent.py`。

设置 `SMARTLANGCHAIN_API_KEY`、`SMARTLANGCHAIN_BASE_URL` 和 `SMARTLANGCHAIN_MODEL` 后，可用 `python examples/tool_agent.py --real-model` 体验兼容服务的工具调用及多轮对话。示例只注册整数加法工具，策略限制两个操作数的绝对值不超过 100；模型可能直接回答而不调用工具。省略 `--real-model` 时使用预设工具调用，不请求网络。真实请求会发送对话和工具描述，并可能产生费用。

向量检索可用于 RAG 链，也可查看相似度分数：

```python
from smartlangchain import Document, HashEmbeddings, InMemoryVectorStore

store = InMemoryVectorStore(HashEmbeddings())
store.add_documents([Document("检索器查找文档"), Document("模板组合提示")])
print(store.similarity_search_with_score("检索文档", k=2))
retriever = store.as_retriever(k=1, min_score=0.1)
print(retriever.invoke("检索文档"))
```

可将本地文件加载、切分后加入索引：

```python
from smartlangchain import BoundaryTextSplitter, DirectoryLoader, HashEmbeddings, InMemoryVectorStore

documents = DirectoryLoader("./my-documents").load()  # 递归加载 .txt 和 .md
chunks = BoundaryTextSplitter(chunk_size=500, chunk_overlap=50).split_documents(documents)
store = InMemoryVectorStore(HashEmbeddings())
store.add_documents(chunks)
for doc in store.as_retriever(k=2).invoke("查询内容"):
    print(doc.metadata["source"], doc.metadata["start"], doc.text)
```

加载器默认使用 UTF-8 严格解码；`TextLoader` 加载单文件，`DirectoryLoader` 按文件名排序、默认递归遍历并忽略目录中的符号链接，支持通过 `extensions` 和 `recursive` 调整范围。读取和解码错误会直接抛出，不会静默跳过。`source` 是本机绝对路径，`start` 是切分后的字符偏移；分享检索结果前请按需移除本机路径。PDF、Word 等二进制文件需要自行转换为文本或编写自定义加载器。

需要先处理各个文档片段、再汇总时，可以使用 `MapReduceDocuments(mapper, reducer)`：`mapper` 接收单个 `Document`，`reducer` 接收按输入顺序排列的映射结果列表。两者都可以是 Runnable 或同步函数；例如分段摘要后合并，见 `examples/map_reduce.py`。同步调用依次处理，异步调用按 `max_concurrency` 限制并发并保持结果顺序；映射失败会传播异常，且不调用汇总步骤。空文档列表会交给汇总器处理。`stream` 和 `astream` 先完成全部映射，再分别透传汇总器的同步或异步流；异步提前退出时需要关闭流，示例见 `examples/async_map_reduce.py`。该组件不会自动分块或限制汇总提示长度。

`CSVLoader` 将每条记录转换为一个文档，可选择正文列和元数据列：

```python
from smartlangchain import CSVLoader, BM25Retriever

rows = CSVLoader("./catalog.csv", content_columns=("title", "description"),
                 metadata_columns=("category",)).load()
results = BM25Retriever(rows, where={"category": "guide"}).invoke("检索")
```

CSV 必须包含唯一且非空的表头，每条记录的字段数须与表头一致；读取错误会直接抛出。默认正文包含全部列，`content_columns` 可限制发送到模型的字段；`metadata_columns` 以字符串形式保留指定字段，不能使用保留名 `source`、`row`、`start`。`row` 从 1 开始，表示数据记录顺序，不是文件物理行号；空行跳过，引号内换行仍属于同一条记录。默认使用 `utf-8-sig` 兼容 UTF-8 BOM，可通过 `encoding` 和 `delimiter` 指定其他编码与分隔符。目录加载器不会自动把 CSV 解析成行。

`JSONLinesLoader("./documents.jsonl", text_key="text", metadata_keys=("category",))` 将每行 JSON 对象的字符串字段加载为正文，并保留选定的标量字段作为元数据。空行会跳过；`row` 为从 1 开始的记录序号，`line` 为物理行号，`source` 为文件路径，`start` 由切分器生成且相对于正文。指定字段缺失、重复键、非有限数字或非法 JSON 会报错并标明行号；`source`、`row`、`line`、`start` 是保留元数据名。默认使用兼容 BOM 的 UTF-8；目录加载器不会自动解析 JSON Lines。

加载器也提供 `lazy_load()` 迭代器。CSV 和 JSON Lines 按记录读取，目录加载器按文件读取，`TextLoader` 仍一次读取整个文件；自定义加载器未重写时会回退到 `load()`。提前退出时应关闭迭代器，例如 `with closing(loader.lazy_load()) as documents:`（先从 `contextlib` 导入 `closing`）。逐条读取可能在已处理部分记录后才遇到错误，应用需处理已产生的索引写入等副作用；`load()` 则仍返回完整列表或抛出异常。

两种切分器也提供 `iter_split_documents(documents)`，可以直接接收加载器迭代器并逐个生成分块，提前关闭时会关闭上游迭代器；`split_documents` 仍返回列表。每项必须是文本为字符串、元数据为字典的 `Document`，无效项会在切分时抛出 `TypeError`。配合小批量 `add_documents` 可减少构建过程中的临时内存，示例见 `examples/lazy_index.py`。内存索引本身仍会保留全部已添加的分块；如果后续批次失败，先前已写入的批次不会回滚。

`BoundaryTextSplitter` 在最大字符数内依次优先查找段落、换行、中文句号及其他指定分隔符，找不到合适位置时按字符数截断。分隔符保留在分块中，重叠长度按字符计算，`start` 可用于定位原文；`separators=(...)` 可自定义边界优先级。它不是分词器或语义切分器；如需固定长度，仍可使用 `TextSplitter`。

两种切分器都会在已有 `metadata["start"]` 的基础上累加新分块的字符偏移，便于多次切分后定位；已有值必须是非负整数，不符合时抛出异常。每个分块都会深拷贝元数据，避免修改嵌套内容时影响原文档或其他分块；元数据因此需要支持深拷贝。自定义加载器应保证偏移与输入文本对应。CSV 的正文是根据列值生成的文本，其 `start` 相对于该行生成的正文，并非 CSV 文件的字符位置。

`RetrievalQA` 可将检索与回答组合为一步，并返回检索到的文档以便展示来源：

```python
from smartlangchain import FakeChatModel, RetrievalQA

qa = RetrievalQA(store.as_retriever(k=2, min_score=0.1),
                 FakeChatModel("示例回答：检索器用于查找相关文档 [1]。"),
                 max_context_chars=12000)
result = qa.invoke("检索器的作用是什么？")
print(result["answer"])
for document in result["documents"]:
    print(document.metadata.get("source"), document.text)
```

返回的 `documents` 与提示中的 `[1]`、`[2]` 按顺序对应，是检索结果的深拷贝；自定义文档元数据须支持深拷贝。模型不一定会正确引用来源，需要应用自行验证。没有检索结果时返回固定提示且不会调用模型；向量检索应按实际情况设置 `min_score`，否则低相关性文档也可能被返回。默认提示要求模型把参考资料当作数据，这不能保证抵御提示注入。支持通过 `prompt=` 自定义提示、通过 `ainvoke` 组合异步组件；离线完整示例见 `examples/retrieval_qa.py`。

可选的 `max_context_chars` 限制参考资料的字符数，包含编号和文档间的换行；按检索顺序保留文档，必要时截断最后一篇，返回的来源包含实际使用的片段。启用时跳过空白文档；如果某篇文档能放入的前缀只有空白，也会跳过并尝试后续文档。若没有非空白资料能放入预算则返回固定提示。该限制不包含问题或提示模板，也不是 token 限制；默认不设上限。同样适用于异步、流式和多轮检索问答。

使用 `qa.stream_events(question)` 或 `qa.astream_events(question)` 可分别同步或异步接收 `sources`（文档列表）、若干 `delta`（文本分块）以及最后的 `end` 事件；没有检索结果时同样返回空来源和固定提示。调用方应完整消费或显式关闭迭代器，只有收到 `end` 才表示流程正常完成，出错时之前显示的文本可能不完整。来源文档可能包含本地路径等敏感元数据，应按需脱敏。原有 `qa.stream` 和 `qa.astream` 保持单次返回完整结果的行为；异步事件流的分块取决于模型的 `astream` 实现。离线示例见 `examples/streaming_rag.py` 和 `examples/async_streaming_rag.py`。

需要处理多轮追问时，可以让改写组件利用历史生成独立的检索问题，并通过记忆包装器保存回答：

```python
from smartlangchain import ConversationalRetrievalQA, InMemoryChatHistory, RunnableLambda, RunnableWithMessageHistory

# 这里仅为演示，实际应用可替换成提示模板与模型组成的改写链。
rewriter = RunnableLambda(lambda inputs: "检索器 " + inputs["question"])
chat_qa = ConversationalRetrievalQA(qa, question_rewriter=rewriter)
conversation = RunnableWithMessageHistory(chat_qa, InMemoryChatHistory(), output_key="answer")
first = conversation.invoke({"session_id": "alice", "question": "检索器是什么？"})
second = conversation.invoke({"session_id": "alice", "question": "它有什么作用？"})
print(second["retrieval_query"], second["answer"], second["documents"])
```

改写器接收 `question` 和 `history`（用户与助手消息列表），仅在历史非空时调用，返回非空字符串；未配置时直接检索原问题。改写后的问题同时用于检索和回答，结果包含 `retrieval_query`、`answer` 和 `documents`。记忆只存原问题与回答，不保存检索文档；改写错误会影响检索质量。`examples/conversational_rag.py` 使用聊天提示展示如何把历史交给改写模型；默认使用预设回复，配置聊天模型环境变量后可运行 `python examples/conversational_rag.py --real-model`。加上 `--interactive` 可连续输入问题，输入 `exit` 或 `退出` 结束；记忆仅保存在当前进程，改写只使用最近三轮。示例资料固定为 `guide.md` 的一段文本，使用离线词项检索；离线模型的改写和回答均为预设文本，不会理解自定义问题。真实模式每次追问可能发起改写和回答两次请求，并发送历史与检索资料。

多轮问答也可调用 `conversation.stream_events({"session_id": "alice", "question": "它有什么作用？"})` 或对应的异步 `conversation.astream_events(...)`。它先返回 `query`（实际检索问题），再返回 `sources` 和 `delta`，仅在上游流完整结束、回答成功写入历史后返回 `end`。提前关闭、上游错误或存储失败时不会返回 `end`；存储失败可能发生在文本已经显示之后，异步存储写入开始后取消也可能仍会完成。需以 `output_key="answer"` 构造记忆包装器，并完整遍历或关闭迭代器；只保存原问题和最终回答，来源不会存入历史。完整离线示例见 `examples/conversational_streaming_rag.py` 和 `examples/async_streaming_rag.py`。

`HashEmbeddings` 是无需模型的确定性词项哈希，存在哈希碰撞，不具备语义理解；真实语义检索可通过实现 `Embeddings` 的 `embed_documents` 和 `embed_query` 接入自己的模型或服务。两者必须返回同维度的有限非零向量；空文本或只有不受支持字符的输入可能得到零向量而报错。向量索引在内存中使用精确余弦检索；`min_score` 的范围是 -1 到 1，不指定时负相似度结果也可能返回。添加失败不会写入部分文档，索引保存文档副本。

向量检索可按元数据进行过滤；知识库文件更新时，也可删除旧来源后重新添加：

```python
filtered = store.as_retriever(k=4, where={"source": "/data/guide.md"})
documents = filtered.invoke("检索问题")
# 重新加载并切分文件后，new_chunks 的 source 必须均为同一来源。
removed = store.replace_source("/data/guide.md", new_chunks)  # 返回替换掉的旧分块数
# 若只需删除，使用 store.delete_sources(["/data/guide.md"])。
```

`where` 支持顶层字符串键与 JSON 标量的精确类型和值匹配，多个条件同时满足；缺失字段不匹配，`True` 不等于整数 `1`。过滤在计算排名前执行。它是检索功能，不是权限隔离或访问控制；应用仍需自行校验访问权限。`delete_sources` 删除匹配 `metadata["source"]` 的所有分块；`replace_source` 在所有新分块完成向量化并通过验证后才替换旧分块，空列表不允许用于替换。修改仅在内存中生效，需重新调用 `save_local` 才会更新快照；该存储不支持并发读写。

多个来源可以一起更新：`store.replace_sources({"a.md": chunks_a, "b.md": chunks_b})`。每组必须是非空的 `Document` 列表，且每个分块的 `metadata["source"]` 与对应键一致；返回各来源被替换的旧分块数量，新来源返回 0。所有新分块会合并为一次嵌入调用，全部通过验证后才更新内存索引；失败时原索引保持不变，但嵌入调用产生的外部费用或缓存副作用不会回滚。新分块位于对应旧来源首次出现的位置，新来源按映射顺序追加。此方法仅作用于向量索引，不会同步更新其他关键词索引或磁盘快照。

也可使用操作符筛选多个值或数值范围，例如：

```python
where = {
    "category": {"$in": ["guide", "tutorial"]},
    "year": {"$gte": 2023, "$lt": 2026},
    "status": {"$ne": "archived"},
}
retriever = store.as_retriever(k=4, where=where)
```

`$in` 接收非空标量列表，`$ne` 排除指定标量；它们和直接匹配一样区分类型。`$gt`、`$gte`、`$lt`、`$lte` 比较有限数值，整数和浮点数按数值比较，布尔值不参与范围比较。同一字段的多个操作符以及多个字段之间均为 AND，缺失字段对所有操作符都不匹配。操作符映射不能空置，未知操作符或非法参数会报错；不支持嵌套字段或逻辑 OR。筛选条件会复制，适用于向量、MMR 和两个关键词检索器。

向量库也支持最大边际相关性（MMR）检索，以减少高度相似的结果：

```python
diverse = store.as_mmr_retriever(k=4, fetch_k=20, lambda_mult=0.5, min_score=0.1)
documents = diverse.invoke("检索问题")
```

MMR 先按查询余弦相似度选取最多 `fetch_k` 个候选，再依次平衡相关性与已选文档的相似度；第一条始终是最相关的结果。`lambda_mult` 在 0 到 1 之间，越大越重视相关性；`fetch_k` 不能小于 `k`。`where` 和 `min_score` 在筛选候选时生效，分数阈值是查询相似度，不是 MMR 分数。同分按候选排名顺序处理，返回的文档是副本；该方法对内存候选集逐个比较，适合小规模数据。

可使用加权倒数排名融合（RRF）组合不同检索器，无需让它们提供相同尺度的分数：

```python
from smartlangchain import BM25Retriever, EnsembleRetriever

lexical = BM25Retriever(chunks, k=4, k1=1.5, b=0.75)
vector = store.as_retriever(k=4, min_score=0.1)
hybrid = EnsembleRetriever([lexical, vector], weights=[1, 1], k=4)
documents = hybrid.invoke("检索文档")
```

融合只考虑各结果的名次，按 `weight / (rank_constant + rank)` 累加；同一检索器的重复项只计一次，权重为零的检索器不会调用。默认依据文本、`source`、`row` 和 `start` 去重，保留首次出现的文档；`row` 和 `start` 必须是整数才参与标识，缺失或其他类型按无值处理。同一 CSV 中内容相同但行号不同的记录会分别保留；其他元数据不参与判重，可用 `key=` 提供返回可哈希标识的函数。异步调用会并发运行各检索器，应用需保证共享组件线程安全。内置哈希向量仍是词项演示，不等同于语义向量；接入真实嵌入模型后，融合才能利用其语义信号。离线示例见 `examples/hybrid_retrieval.py`。

`InMemoryRetriever` 和 `BM25Retriever` 在建索引时复制文档，返回结果和 `documents`、`vectors` 属性也都是副本，避免外部修改导致索引与文本不一致。可使用 `add_documents([...])` 添加文档、`replace_source(source, new_chunks)` 替换同一来源的全部分块、`replace_sources({source: new_chunks, ...})` 批量替换或添加来源、`delete_sources([source])` 删除来源；单来源替换和删除返回处理的分块数，批量替换返回各来源的替换数量。批量操作先验证并处理所有新分块，成功后再更新该检索器。混合检索的关键词和向量索引需要分别更新，两个更新不是一个事务；任一步失败时应用应处理索引不一致。当前内存检索器不支持并发读写。

如果希望统一管理这两种索引，可使用 `InMemoryHybridIndex`：

```python
from smartlangchain import Document, HashEmbeddings, InMemoryHybridIndex

index = InMemoryHybridIndex([Document("旧检索资料", {"source": "guide.md"})], HashEmbeddings())
index.replace_sources({"guide.md": [Document("新检索资料", {"source": "guide.md"})]})
print(index.invoke("检索"))
index.delete_sources(["guide.md"])
```

它将 BM25 和向量结果按倒数排名融合，`k` 控制最终数量，`candidate_k` 控制各路候选数量，`weights` 可调整权重，`where` 同时应用于两路。替换和删除会先准备两份新索引，全部成功后切换检索视图；已开始的查询使用原视图。多个更新调用需由应用串行执行，嵌入模型需自行保证查询与更新并发时的安全性。该组件只管理内存索引，不自动保存到磁盘，也不会回滚嵌入服务的费用或缓存副作用。

`BM25Retriever` 使用 BM25 Okapi 词项评分：`k1` 控制词频饱和，`b` 控制文档长度归一化（范围 0 到 1），只返回匹配词项的文档；重复查询词只计一次，同分按索引顺序返回。它与 `InMemoryRetriever` 使用相同的简单分词：英文按字母数字序列切分，中文按单字切分；不进行中文分词、同义词扩展或语义检索。它同样支持增量添加和异步调用，适合小型内存数据集，每次查询会重新计算统计量。

对一个问题生成多个查询可以扩大召回范围：

```python
from smartlangchain import MultiQueryRetriever, RunnableLambda

expand = RunnableLambda(lambda question: ["检索器", "文档查找"])
multi = MultiQueryRetriever(lexical, expand, k=4, max_queries=3)
documents = multi.invoke("如何找到相关资料？")
```

查询生成器接收问题字符串并返回字符串列表，可替换为提示词、模型和解析器组成的链，离线示例见 `examples/multi_query.py`。默认先查询原问题，再按生成顺序查询；去除首尾空白及完全相同的查询，`max_queries` 限制总查询数（包含原问题），`include_original=False` 可关闭原问题查询。各路结果按名次逐轮交替合并，使用与 `EnsembleRetriever` 相同的默认文档标识去重，也可传 `key=`；这不是相关性重排序。异步调用并发执行各查询，使用共享检索器时需自行保证线程安全，失败会传播；额外查询可能增加延迟或费用。

可使用 `RerankingRetriever(retriever, scorer, k=4)` 对召回文档重排序：评分器接收 `{"query": 问题, "document": 文档}`，返回有限实数，分数越高越靠前；同分保留原召回顺序。可选 `min_score` 按评分器的分数筛选，并用 `max_concurrency` 限制异步评分并发。`invoke` 和 `ainvoke` 返回文档列表，`invoke_with_scores` 和 `ainvoke_with_scores` 返回 `(文档, 分数)` 对，适合展示或调试；分数由自定义评分器定义，不一定是概率或余弦相似度。每次调用都会重新检索和评分。评分器收到文档副本，返回结果也与原召回文档隔离；任一评分失败则整个调用失败。此组件不提供内置重排模型，可接入应用自己的评分器；离线示例见 `examples/reranking.py`。

两个关键词检索器也支持 `where={"group": "a"}`，匹配规则与向量检索相同，过滤发生在排名和 `k` 截取之前；BM25 的词频统计仅使用过滤后的文档。混合检索时，必须在每个分支分别配置过滤，例如 `BM25Retriever(chunks, where=where)` 和 `store.as_retriever(where=where)`；融合器不会自动把一个分支的过滤条件应用到其他分支。过滤条件在创建检索器时复制，不能代替应用的权限控制。

检索质量可以使用人工标注的查询集进行评估：

```python
from smartlangchain import RetrievalEvaluator, RetrievalExample

cases = [RetrievalExample("检索文档", {"retrieval.md"}),
         RetrievalExample("提示模板", {"prompt.md"})]
report = RetrievalEvaluator(hybrid, k=2).evaluate(cases)
print(report.hit_rate, report.precision, report.recall, report.mean_reciprocal_rank,
      report.mean_average_precision, report.mean_ndcg)
```

默认以文档元数据中的 `source` 作为 ID，可通过 `document_id=` 指定其他字符串标识。评测只看前 `k` 条：Precision@k 的分母固定为 `k`，不足 `k` 条按未命中计算；Recall@k 是命中的不同相关 ID 占标注 ID 的比例；MRR@k 使用第一个相关结果的倒数排名；Hit@k 表示至少命中一条。AP@k 将每个首次命中位置的 Precision 相加后除以标注相关 ID 总数，MAP@k 为各查询 AP 的平均值；NDCG@k 使用二值相关性，按排名折损，并以最多 `k` 个相关结果的理想排序归一化。重复 ID 占用排名但只计算一次命中；汇总值为各查询指标的算术平均。每条样例必须至少有一个相关 ID，检索失败或缺少 ID 会直接报错。运行 `examples/evaluate_retrieval.py` 可对比词项余弦和 BM25 的逐题排序及汇总分数；小型演示集只能验证流程，不代表真实业务质量。也可使用 `aevaluate` 调用异步检索器。

索引可以保存为本地 JSON 快照，并在后续启动时恢复，无需重新嵌入已保存文档：

```python
from smartlangchain import HashEmbeddings, InMemoryVectorStore

# 使用上面已创建并填充的 store；实际应用中应将文件放到受保护的目录。
store.save_local("my-index.json", embedding_id="hash-v1-dim128")
restored = InMemoryVectorStore.load_local(
    "my-index.json", HashEmbeddings(128), embedding_id="hash-v1-dim128"
)
print(restored.as_retriever(k=1).invoke("检索文档"))
```

`embedding_id` 由调用方指定并在加载时校验，应包含模型、版本、维度及影响向量的配置；它不能自动识别错误配置，加载时仍须提供与建库时相同的模型。保存会原子替换目标文件，文件包含明文文档、元数据和向量；请自行保护并避免提交到公开仓库。元数据须是标准 JSON 对象，不能包含循环引用或非有限数字。快照加载到内存中，仅适合小规模数据，并非数据库或并发写入方案。

也可以使用兼容 [Embeddings API](https://platform.openai.com/docs/api-reference/embeddings/create) 的模型服务：

```python
import os
from smartlangchain import Document, InMemoryVectorStore, OpenAICompatibleEmbeddings

embeddings = OpenAICompatibleEmbeddings(
    model=os.environ["SMARTLANGCHAIN_EMBEDDING_MODEL"],
    api_key=os.environ["SMARTLANGCHAIN_API_KEY"],
    base_url=os.environ["SMARTLANGCHAIN_BASE_URL"],  # API 前缀，适配器会追加 /embeddings
    batch_size=64,
)
store = InMemoryVectorStore(embeddings)
store.add_documents([Document("检索器查找文档"), Document("模板组合提示")])
print(store.as_retriever(k=1).invoke("怎样找到文档？"))
```

适配器按批发送文本并按返回的索引还原顺序，不自动重试；批量大小与模型名称应按服务商要求配置。文档和查询会发送到配置的服务并可能产生费用。该适配器仅覆盖常见的浮点向量响应格式，具体兼容性取决于服务商；不同模型、维度或配置的向量不应混用。

要把真实嵌入和聊天模型组合为带来源的问答，可同时设置 `SMARTLANGCHAIN_API_KEY`、`SMARTLANGCHAIN_BASE_URL`、`SMARTLANGCHAIN_MODEL` 和 `SMARTLANGCHAIN_EMBEDDING_MODEL`，然后运行：

```bash
python examples/retrieval_qa.py --real-model --directory ./my-docs --question "我的资料讲了什么？"
```

`--directory` 可省略，默认读取 `examples/data`；目录会递归读取 UTF-8 编码的 `.txt` 和 `.md` 文件。`--top-k 3` 可将最多三个片段传给模型，输出中的编号与提示词中的来源编号对应。真实模型模式还可设置 `--min-score 0.5` 过滤余弦相似度低于阈值的片段；阈值范围为 -1 到 1，默认不过滤，应根据嵌入模型和资料调整。没有结果时不会调用聊天模型。

默认情况下嵌入模型与聊天模型使用相同地址和密钥。如果嵌入模型使用其他服务，请**同时**设置 `SMARTLANGCHAIN_EMBEDDING_BASE_URL` 和 `SMARTLANGCHAIN_EMBEDDING_API_KEY`；只设置其中一个会报错。聊天模型仍使用 `SMARTLANGCHAIN_BASE_URL` 和 `SMARTLANGCHAIN_API_KEY`。

真实模型模式每次运行都会重新嵌入资料并发送问题，可能产生费用。省略 `--real-model` 时使用离线词项检索和固定提示，即使环境变量已设置也不会发送网络请求；`--min-score` 不适用于离线模式。来源可能相关性较低，模型回答也未经过核实。

重复构建索引或检索时，可以给嵌入模型加上内存缓存：

```python
from smartlangchain import CachedEmbeddings, HashEmbeddings, InMemoryEmbeddingCache

cache = InMemoryEmbeddingCache(max_entries=1000)
embeddings = CachedEmbeddings(HashEmbeddings(128), cache, namespace="hash-v1-dim128")
embeddings.embed_documents(["检索文档", "检索文档"])  # 同批重复文本只计算一次
embeddings.embed_query("检索文档")  # 查询缓存与文档缓存独立
cache.clear()
```

`namespace` 应标识模型、版本、维度和影响嵌入结果的配置；重用错误的命名空间会导致错误结果。缓存按最近使用顺序淘汰，只保存在本进程；底层缓存操作支持多线程，但同时发生的未命中可能重复请求模型，`clear()` 也不会取消进行中的请求。缓存键使用文本哈希，但哈希及向量仍可能暴露信息，不应作为隐私保护机制。失败或无效批次不会写入部分新向量。

需要跨进程保存时，可以使用 `SQLiteEmbeddingCache`：

```python
from smartlangchain import CachedEmbeddings, HashEmbeddings, SQLiteEmbeddingCache

cache = SQLiteEmbeddingCache("embeddings.sqlite")
embeddings = CachedEmbeddings(HashEmbeddings(128), cache, namespace="hash-v1-dim128")
embeddings.embed_documents(["检索文档"])
```

SQLite 缓存保存在指定文件中，父目录需已存在；每次操作使用独立连接，批量写入在事务中完成。它不自动淘汰条目，`clear()` 会清空该文件中所有命名空间的嵌入缓存；并发未命中仍可能重复调用模型。调用方需要管理文件权限和磁盘空间，数据库损坏或存储出错会直接抛出异常。离线示例见 `examples/sqlite_embedding_cache.py`。

`examples/basic_rag.py` 展示切分、检索、组合提示和模型调用。默认假模型不会生成真正的回答，但可离线验证流程。若使用兼容服务，在可信环境配置环境变量后显式启用真实模型：

```bash
export SMARTLANGCHAIN_API_KEY="your-key"
export SMARTLANGCHAIN_BASE_URL="https://your-provider.example/v1"
export SMARTLANGCHAIN_MODEL="your-model"
python examples/basic_rag.py --real-model
```

PowerShell 使用 `$env:SMARTLANGCHAIN_API_KEY="your-key"` 等语法设置变量。`base_url` 应指向服务的 API 前缀，适配器会追加 `/chat/completions`；文档和问题会发送至该服务。使用可信 HTTPS 端点，除本地服务外避免明文 HTTP。模型、工具模型和嵌入适配器把凭据设置为不随 Python 默认重定向处理转发的请求头；如服务重定向，应改用最终 API 地址，自定义 HTTP 处理器的行为需自行确认。不要提交密钥或 `.env` 文件。模型连接需自行提供可用服务；本项目不保证不同供应商的完整兼容性。

普通聊天模型在服务明确返回截断、过滤或工具调用等非正常文本结束原因时抛出 `ModelResponseError`，不会将部分内容当成完整回答保存到会话记忆；`reason` 属性可用于区分已识别原因。同步流式响应也使用该异常，缺少正常结束标志时的原因为 `incomplete_stream`；异常发生前可能已有文本输出。为兼容部分服务，若非流式响应省略结束原因，仍会接受其文本，因此无法确认这类响应是否完整。工具调用应使用 `OpenAICompatibleToolModel`。

聊天模型和工具模型可共享生成配置：

```python
import os
from smartlangchain import ChatGenerationOptions, OpenAICompatibleChatModel

options = ChatGenerationOptions(temperature=0.2, max_completion_tokens=512)
model = OpenAICompatibleChatModel(
    model=os.environ["SMARTLANGCHAIN_MODEL"], api_key=os.environ["SMARTLANGCHAIN_API_KEY"],
    base_url=os.environ["SMARTLANGCHAIN_BASE_URL"], options=options,
)
```

支持可选的 `temperature`、`top_p`、`max_completion_tokens` 或旧版 `max_tokens`；两种 token 上限不能同时设置。未配置的参数不会发送，交由服务端决定；相同配置也适用于流式和工具模型调用。具体模型和服务商可能不支持某些参数，需按其接口要求设置。若输出因上限截断，会按前述规则报告不完整响应。

## 开发和贡献

欢迎通过 Issue 讨论设计或提交 Pull Request。开发环境、测试命令和贡献约定见 [CONTRIBUTING.md](CONTRIBUTING.md)，具体许可见 [LICENSE](LICENSE)。

发布前可执行 `python scripts/verify_wheel.py`：脚本在临时目录构建 wheel，建立独立虚拟环境，验证从安装包导入并运行测试。构建隔离环境可能需要下载构建依赖；脚本不会发布到包仓库。

## 后续方向

项目将逐步探索原生异步模型流、数据库型向量索引和更完整的 Agent 能力；这些是规划，当前版本尚未实现。
