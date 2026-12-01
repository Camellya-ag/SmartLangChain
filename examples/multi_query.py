"""Expand a question with an offline model and search multiple queries."""
from smartlangchain import (BM25Retriever, Document, FakeChatModel, JsonOutputParser,
                            MultiQueryRetriever, PromptTemplate, RunnableLambda)

documents = [Document("检索器用于查找文档", {"source": "retrieval.md"}),
             Document("提示模板组合问题与上下文", {"source": "prompt.md"})]
generator = (RunnableLambda(lambda question: {"question": question})
             | PromptTemplate("为问题生成查询列表：{question}")
             | FakeChatModel('["检索器", "文档查找"]')
             | JsonOutputParser())
retriever = MultiQueryRetriever(BM25Retriever(documents), generator, k=2, max_queries=3)

if __name__ == "__main__":
    for document in retriever.invoke("如何找到资料？"):
        print(document.metadata["source"], document.text)
