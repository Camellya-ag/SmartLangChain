"""Validate a model's JSON response against a small declared structure."""
from smartlangchain import FakeChatModel, PromptTemplate, StructuredOutputParser

reference = StructuredOutputParser({"title": str, "page": int}, optional=("page",))
parser = StructuredOutputParser({"topic": str, "items": list[str], "references": [reference], "ready": bool},
                                optional=("items", "references"))
prompt = PromptTemplate("请提取主题：{text}\n{instructions}")
chain = prompt | FakeChatModel('{"topic":"链式组合","items":["提示词","模型","解析器"],'
                               '"references":[{"title":"入门指南"}],"ready":true}') | parser

if __name__ == "__main__":
    print(chain.invoke({"text": "三个链式组合示例", "instructions": parser.format_instructions()}))
