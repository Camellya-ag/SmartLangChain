"""Route a question and add fields without mutating the input mapping."""
from smartlangchain import RunnableAssign, RunnableBranch

route = RunnableBranch([(lambda data: "检索" in data["question"], lambda _: "文档检索")],
                       default=lambda _: "普通问答")
pipeline = RunnableAssign({"route": route})

if __name__ == "__main__":
    print(pipeline.invoke({"question": "如何检索文档？"}))
    print(pipeline.invoke({"question": "你好"}))
