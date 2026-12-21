"""Opens a call, prints "started", then waits to be killed (the lifecycle test SIGKILLs it)."""

import asyncio
import sys

from omp_client import OmpClient


async def main(base: str) -> None:
    client = OmpClient(base)
    await client.connect()
    await client.wait_for("session.started", timeout=30)
    print("started", flush=True)
    await asyncio.sleep(3600)


asyncio.run(main(sys.argv[1]))
