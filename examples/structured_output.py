"""Validate a model's JSON response against a small declared structure."""
from smartlangchain import FakeChatModel, PromptTemplate, StructuredOutputParser

parser = StructuredOutputParser({"topic": str, "items": int, "ready": bool}, optional=("items",))
prompt = PromptTemplate("请提取主题：{text}\n{instructions}")
chain = prompt | FakeChatModel('{"topic":"链式组合","items":3,"ready":true}') | parser

if __name__ == "__main__":
    print(chain.invoke({"text": "三个链式组合示例", "instructions": parser.format_instructions()}))
