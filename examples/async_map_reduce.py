"""Map documents asynchronously and stream the ordered summary."""
import asyncio
from contextlib import aclosing

from smartlangchain import AsyncRunnableLambda, Document, MapReduceDocuments, Runnable


async def summarize(document):
    await asyncio.sleep(0)
    return document.text


class StreamingReducer(Runnable):
    def invoke(self, summaries):
        return " / ".join(summaries)

    async def astream(self, summaries):
        for index, summary in enumerate(summaries):
            if index:
                yield " / "
            yield summary


async def main():
    chain = MapReduceDocuments(AsyncRunnableLambda(summarize), StreamingReducer(), max_concurrency=2)
    documents = [Document("检索相关资料"), Document("汇总回答")]
    async with aclosing(chain.astream(documents)) as chunks:
        async for chunk in chunks:
            print(chunk, end="", flush=True)
    print()


if __name__ == "__main__":
    asyncio.run(main())
