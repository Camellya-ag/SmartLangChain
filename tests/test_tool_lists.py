import unittest
from typing import List

from smartlangchain import AssistantTurn, Tool, ToolAgent, ToolCall, ToolCallingModel, ToolRegistry


class ListModel(ToolCallingModel):
    def __init__(self, arguments):
        self.arguments, self.messages = arguments, []

    def complete(self, messages, tools):
        self.messages.append(list(messages))
        if len(self.messages) == 1:
            return AssistantTurn(None, (ToolCall("call", "summarize", self.arguments),))
        return AssistantTurn(messages[-1]["content"])


class ToolListTest(unittest.IsolatedAsyncioTestCase):
    async def test_schema_validation_and_mutation_isolation(self):
        def summarize(values: list[int], tags: List[str] = []):
            tags.append("used")
            values.append(9)
            return len(values)

        tool = Tool(summarize)
        properties = tool.to_schema()["function"]["parameters"]["properties"]
        self.assertEqual(properties["values"], {"type": "array", "items": {"type": "integer"}})
        self.assertEqual(properties["tags"], {"type": "array", "items": {"type": "string"}})
        original = {"values": [1, 2], "tags": ["original"]}
        self.assertEqual(tool.invoke(original), 3)
        self.assertEqual(original, {"values": [1, 2], "tags": ["original"]})
        self.assertEqual(tool.invoke({"values": []}), 1)
        self.assertEqual(tool.validate_arguments({"values": []})["tags"], [])
        for invalid in ([True], [1, "2"], None, (1, 2)):
            with self.subTest(invalid=invalid), self.assertRaises(TypeError):
                tool.invoke({"values": invalid})

    async def test_policy_and_error_handler_cannot_modify_list_arguments(self):
        received = []

        def summarize(values: list[int]):
            received.append(list(values))
            return sum(values)

        def policy(calls):
            self.assertEqual(calls[0].arguments["values"], (1, 2))
            with self.assertRaises(TypeError):
                calls[0].arguments["values"][0] = 99
            return True

        for asynchronous in (False, True):
            agent = ToolAgent(ListModel('{"values":[1,2]}'), ToolRegistry([Tool(summarize)]), tool_policy=policy)
            self.assertEqual(await agent.ainvoke("q") if asynchronous else agent.invoke("q"), "3")
        self.assertEqual(received, [[1, 2], [1, 2]])

        def fail(values: list[int]):
            raise ValueError("failed")

        observed = []
        def handler(request, error):
            observed.append(request.arguments["values"])
            return "error"

        agent = ToolAgent(ListModel('{"values":[1,2]}'), ToolRegistry([Tool(fail, name="summarize")]),
                          tool_error_handler=handler)
        self.assertEqual(agent.invoke("q"), "error")
        self.assertEqual(observed, [(1, 2)])

    async def test_invalid_list_arguments_block_the_batch(self):
        called = []
        def summarize(values: list[int]):
            called.append(values)

        agent = ToolAgent(ListModel('{"values":[true]}'), ToolRegistry([Tool(summarize)]))
        with self.assertRaises(TypeError):
            agent.invoke("q")
        self.assertEqual(called, [])


if __name__ == "__main__":
    unittest.main()
