"""Select a fixed example according to the current topic."""
from smartlangchain import FakeChatModel, FewShotPromptTemplate, PromptTemplate

examples = {"检索": {"question": "检索器是什么？", "answer": "用于查找资料。"},
            "提示": {"question": "提示模板是什么？", "answer": "用于组合模型输入。"}}
prompt = FewShotPromptTemplate(PromptTemplate("问题：{question}\n回答：{answer}"),
                               example_selector=lambda value: [examples[value["topic"]]],
                               suffix="问题：{question}\n回答：")
chain = prompt | FakeChatModel(lambda value: value)

if __name__ == "__main__":
    print(chain.invoke({"topic": "检索", "question": "如何找到文档？"}))
