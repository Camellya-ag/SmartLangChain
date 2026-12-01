# 动手理解一条 RAG 链

本教程使用离线假模型，展示文档如何经过切分、检索、提示模板和模型。先按 [README](README.md) 安装项目，再将下面代码保存为 `first_rag.py` 并运行。

## 1. 准备和切分文档

```python
from smartlangchain import Document, TextSplitter

documents = [Document("检索器查找资料。提示模板组织问题。", {"source": "guide"})]
chunks = TextSplitter(chunk_size=8, chunk_overlap=2).split_documents(documents)

for chunk in chunks:
    print(chunk.metadata["start"], chunk.text)
```

输出：

```text
0 检索器查找资料。
6 料。提示模板组织
12 组织问题。
```

每块最多 8 个字符，相邻块重叠 2 个字符；`start` 是该块在原文中的字符位置。实际切分大小应按资料和模型上下文调整。

## 2. 检索相关片段

在同一文件中继续添加：

```python
from smartlangchain import InMemoryRetriever

retriever = InMemoryRetriever(chunks, k=2)
found = retriever.invoke("检索器")
print("检索:", [doc.text for doc in found])
```

输出：

```text
检索: ['检索器查找资料。']
```

这里使用简单词项匹配：`k=2` 是最多返回两条，实际结果可能更少。它没有语义理解；需要语义检索时可接入合适的嵌入模型。

## 3. 组装提示并调用模型

继续添加：

```python
from smartlangchain import FakeChatModel, PromptTemplate, StringOutputParser

prompt = PromptTemplate("资料：{context}\n问题：{question}")
inputs = {
    "context": "\n".join(doc.text for doc in found),
    "question": "检索器",
}
print(prompt.invoke(inputs))

chain = prompt | FakeChatModel("检索器用于查找资料。") | StringOutputParser()
print("回答:", chain.invoke(inputs))
```

输出：

```text
资料：检索器查找资料。
问题：检索器
回答: 检索器用于查找资料。
```

`|` 将模板输出交给模型，再把模型输出交给解析器。这里的 `FakeChatModel` 返回预设文本，因此只能验证流程，不能根据资料生成答案。若要体验真实模型，请参考 [README](README.md) 中 `basic_rag.py --real-model` 的配置说明。

接下来可阅读 [基础链示例](examples/basic_rag.py)，观察如何用 `RunnableParallel` 自动构造问题和上下文；也可运行 [检索问答示例](examples/retrieval_qa.py)，查看答案及来源文档。
