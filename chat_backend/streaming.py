"""Streaming simulation. This is not a live provider token stream."""
import asyncio
from collections.abc import AsyncIterator

async def simulated_stream(chunks: list[str], delay: float = 0.05) -> AsyncIterator[str]:
    for chunk in chunks:
        await asyncio.sleep(delay)
        yield chunk

async def collect_stream(chunks: list[str], interrupt_after: int | None = None) -> str:
    collected = []
    async for index, chunk in enumerate_stream(chunks):
        if interrupt_after is not None and index >= interrupt_after:
            raise RuntimeError("Stream interrupted before completion.")
        collected.append(chunk)
    return "".join(collected)

async def enumerate_stream(chunks: list[str]):
    index = 0
    async for chunk in simulated_stream(chunks):
        yield index, chunk
        index += 1
