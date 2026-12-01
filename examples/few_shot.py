"""Format a few fixed examples into an offline prompt."""
from smartlangchain import FakeChatModel, FewShotPromptTemplate, PromptTemplate

example = PromptTemplate("问题：{question}\n回答：{answer}")
prompt = FewShotPromptTemplate(example, [{"question": "什么是链？", "answer": "多个组件的组合。"}],
                               prefix="请简短回答：", suffix="问题：{question}\n回答：")
chain = prompt | FakeChatModel(lambda text: "离线模型收到的提示：\n" + text)

if __name__ == "__main__":
    print(chain.invoke({"question": "什么是检索器？"}))
