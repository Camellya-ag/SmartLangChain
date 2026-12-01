"""Compose native async steps with existing synchronous prompt components."""
import asyncio
from smartlangchain import AsyncRunnableLambda, PromptTemplate


async def fake_model(prompt: str) -> str:
    await asyncio.sleep(0)  # Replace with an async model client.
    return f"已处理：{prompt}"


async def main():
    chain = PromptTemplate("介绍{topic}") | AsyncRunnableLambda(fake_model)
    for result in await chain.abatch([{"topic": "链"}, {"topic": "检索"}], max_concurrency=2):
        print(result)


if __name__ == "__main__":
    asyncio.run(main())
