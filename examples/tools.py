"""Explicit tool dispatch; no model or network is needed."""
from smartlangchain import Tool, ToolRegistry


def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


registry = ToolRegistry([Tool(add)])

if __name__ == "__main__":
    print(registry.schemas())
    print(registry.invoke({"name": "add", "arguments": {"a": 12, "b": 30}}))
