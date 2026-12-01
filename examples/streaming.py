"""Demonstrate streaming composition without contacting a model service."""
from smartlangchain import PromptTemplate, Runnable, StringOutputParser


class DemoStreamingModel(Runnable):
    def invoke(self, prompt):
        return "".join(self.stream(prompt))

    def stream(self, prompt):
        yield "示例输出："
        yield prompt


if __name__ == "__main__":
    chain = PromptTemplate("介绍{topic}") | DemoStreamingModel() | StringOutputParser()
    for chunk in chain.stream({"topic": "流式输出"}):
        print(chunk, end="", flush=True)
    print()
