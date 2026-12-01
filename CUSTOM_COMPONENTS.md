# 动手扩展一个检索器

本教程在 [RAG 入门教程](FIRST_RAG.md) 的基础上，演示如何把自己的检索逻辑接入现有问答链。完整代码在 [custom_retriever.py](examples/custom_retriever.py)，安装项目后运行：

```bash
python examples/custom_retriever.py
```

输出：

```text
问题： 检索器怎么工作？
回答： 离线模型收到：
参考资料：[1] 检索器从资料中查找相关内容。
问题：检索器怎么工作？
来源： ['retrieval.md']
问题： 天气怎么样？
回答： 没有找到相关资料，无法回答。
来源： []
```

## 1. 实现输入和输出

示例中的 `KeywordRetriever` 继承 `Runnable`，实现 `invoke(question)`。它检查问题中是否包含预先配置的关键词，并返回对应的 `Document` 列表：

```python
from copy import deepcopy
from smartlangchain import Runnable


class KeywordRetriever(Runnable):
    def __init__(self, entries):
        self.entries = deepcopy(entries)

    def invoke(self, question):
        if not isinstance(question, str):
            raise TypeError("question must be a string")
        return [deepcopy(document) for keyword, document in self.entries if keyword in question]
```

这里的 `entries` 是 `(关键词, Document)` 对的列表。返回列表按配置顺序排列，匹配不到返回空列表。示例使用深拷贝保护文档和嵌套元数据，因此自定义元数据需要支持深拷贝。

## 2. 接入已有问答链

在完整示例中，`RetrievalQA(retriever, model)` 将问题交给检索器，再把返回的文档编入提示词并交给模型。结果中的 `documents` 保留参考资料；当检索器返回空列表时，问答链返回固定提示，不调用模型。

示例使用 `FakeChatModel` 回显提示，方便观察模型收到的上下文；它不会理解问题或生成答案。这里的检索器也只是简单的关键词包含判断，不进行分词、相关性排序或语义检索。

## 3. 继续扩展

- 简单函数可直接传给 `RetrievalQA`，框架会将它包装为 Runnable；需要保存配置或状态时，可以像示例一样定义类。
- 继承 `Runnable` 并实现同步 `invoke` 后，默认 `ainvoke` 会在线程中运行该方法。若接入原生异步客户端，可另行实现 `ainvoke`；同步调用仍需要 `invoke`。
- 接入其他数据源时，保持输入为问题字符串、输出为 `Document` 列表，并记录有意义的来源元数据。排序、数量限制和权限控制需要由检索器或应用自行处理。

接下来可查看 [架构导读](ARCHITECTURE.md) 中的组件入口，或者对比 [检索评估示例](examples/evaluate_retrieval.py) 中不同检索策略的结果。
