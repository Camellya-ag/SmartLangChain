# 动手理解 Runnable 和链

`Runnable` 是可以接收输入并返回输出的组件。`|` 将前一步的输出交给下一步。本教程使用离线组件，先按 [README](README.md) 安装项目，然后将每段代码依次放入同一个 `first_chain.py` 文件并运行。

## 1. 组合简单步骤

```python
from smartlangchain import RunnableLambda

chain = RunnableLambda(lambda text: text.strip()) | (lambda text: text.upper())
print(chain.invoke("  hello chain  "))
```

输出：

```text
HELLO CHAIN
```

输入先去掉两端空白，再转换成大写。普通函数可以直接放在 `|` 右侧，框架会将其包装为 Runnable。下一步收到的类型必须与上一步的返回类型匹配。

## 2. 用多个分支准备提示词

继续添加：

```python
from smartlangchain import (
    Document, FakeChatModel, InMemoryRetriever, PromptTemplate,
    RunnableParallel, RunnablePassthrough, StringOutputParser,
)

documents = [Document("检索器负责查找文档。"), Document("提示模板用于组织问题和资料。")]
retriever = InMemoryRetriever(documents, k=1)
prepare = RunnableParallel({
    "question": RunnablePassthrough(),
    "context": retriever | (lambda docs: "\n".join(doc.text for doc in docs)),
})

question = "检索器如何查找文档？"
print(prepare.invoke(question))

prompt = PromptTemplate("资料：{context}\n问题：{question}")
show_prompt = FakeChatModel(lambda text: "模型收到的提示：\n" + text)
rag_chain = prepare | prompt | show_prompt | StringOutputParser()
print(rag_chain.invoke(question))
```

输出：

```text
{'question': '检索器如何查找文档？', 'context': '检索器负责查找文档。'}
模型收到的提示：
资料：检索器负责查找文档。
问题：检索器如何查找文档？
```

两个分支收到同一个问题：`question` 保留原输入，`context` 检索并拼接资料。它们的结果组成字典，供提示模板填入对应字段。同步调用的分支依次执行；异步调用时才并发执行。这里的假模型只是回显提示，不会生成答案。

## 3. 按输入选择链

继续添加：

```python
from smartlangchain import RunnableBranch

router = RunnableBranch(
    [(lambda text: "文档" in text, rag_chain)],
    default=lambda text: "普通流程收到：" + text,
)
print(router.invoke("你好"))
print(router.invoke(question))
```

输出：

```text
普通流程收到：你好
模型收到的提示：
资料：检索器负责查找文档。
问题：检索器如何查找文档？
```

路由按顺序检查条件，执行第一个匹配的分支；没有匹配时执行 `default`。本例只用关键词演示路由，实际应用应按需求设计条件。

接下来可阅读 [RAG 入门教程](FIRST_RAG.md) 查看切分和检索的中间结果，或运行 [异步链示例](examples/async_chain.py) 了解 `ainvoke` 与批量调用。
