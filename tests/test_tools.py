import unittest

from smartlangchain import RunnableLambda, Tool, ToolRegistry


class ToolTest(unittest.TestCase):
    def setUp(self):
        self.calls = []

        def add(a: int, b: int, *, scale: float = 1.0) -> float:
            """Add two integers and scale the result."""
            self.calls.append((a, b, scale))
            return (a + b) * scale

        self.tool = Tool(add)
        self.registry = ToolRegistry([self.tool])

    def test_schema_and_composition(self):
        schema = self.registry.schemas()[0]
        self.assertEqual(schema["function"]["name"], "add")
        params = schema["function"]["parameters"]
        self.assertEqual(params["required"], ["a", "b"])
        self.assertEqual(params["properties"]["scale"], {"type": "number"})
        self.assertFalse(params["additionalProperties"])
        params["properties"].clear()
        self.assertIn("a", self.tool.to_schema()["function"]["parameters"]["properties"])
        chain = self.registry | RunnableLambda(lambda result: f"result={result}")
        self.assertEqual(chain.invoke({"name": "add", "arguments": {"a": 2, "b": 3, "scale": 2}}), "result=10")
        self.assertEqual(self.tool.invoke({"a": 1, "b": 2}), 3.0)

    def test_reject_invalid_calls_before_execution(self):
        for args in ({"a": 1}, {"a": 1, "b": 2, "extra": 3}, {"a": True, "b": 2},
                     {"a": 1.0, "b": 2}, {"a": 1, "b": 2, "scale": float("nan")}):
            with self.subTest(args=args), self.assertRaises(TypeError):
                self.tool.invoke(args)
        with self.assertRaises(ValueError):
            self.registry.invoke({"name": "unknown", "arguments": {}})
        with self.assertRaises(ValueError):
            self.registry.invoke({"name": "add", "arguments": {}, "extra": 1})
        self.assertEqual(self.calls, [])

    def test_invalid_tool_signatures_and_registry(self):
        with self.assertRaises(ValueError):
            ToolRegistry([self.tool, self.tool])
        with self.assertRaises(ValueError):
            Tool(lambda: None, name="invalid name")
        with self.assertRaises(TypeError):
            Tool(lambda x: x, name="untyped")

        def variadic(*args: int):
            return args

        with self.assertRaises(TypeError):
            Tool(variadic)

        async def asynchronous(x: int):
            return x

        with self.assertRaises(TypeError):
            Tool(asynchronous)

    def test_tool_errors_propagate(self):
        def divide(a: int, b: int) -> float:
            return a / b

        with self.assertRaises(ZeroDivisionError):
            Tool(divide).invoke({"a": 1, "b": 0})


if __name__ == "__main__":
    unittest.main()
