"""Map each text chunk to a short result, then combine the results offline."""
from smartlangchain import (Document, FakeChatModel, MapReduceDocuments, PromptTemplate,
                            RunnableLambda, TextSplitter)

documents = TextSplitter(10, 0).split_documents([Document("检索器查找资料。模板组合提示。")])
mapper = (RunnableLambda(lambda document: {"text": document.text})
          | PromptTemplate("提取摘要：{text}")
          | FakeChatModel(lambda prompt: prompt.removeprefix("提取摘要：")))
reducer = RunnableLambda(lambda summaries: "汇总：" + " / ".join(summaries))
chain = MapReduceDocuments(mapper, reducer)

if __name__ == "__main__":
    print(chain.invoke(documents))
