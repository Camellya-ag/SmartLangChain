"""Compose an async streaming source with an incremental parser."""
import asyncio

from smartlangchain import Runnable, StringOutputParser


class AsyncWords(Runnable):
    def invoke(self, value):
        return "hello " + value

    async def astream(self, value):
        yield "hello "
        await asyncio.sleep(0)
        yield value


async def main():
    chain = AsyncWords() | StringOutputParser()
    async for chunk in chain.astream("world"):
        print(chunk, end="", flush=True)
    print()


if __name__ == "__main__":
    asyncio.run(main())
