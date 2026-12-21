"""Model load time of the call's llama-server (spawn until /v1/models lists its alias), cold and warm.

Cold: the GGUF files are first copied with `ditto --nocache` to a fresh path, so none of their pages is in the
page cache, and the server loads that copy. Warm: the configured files, loaded again right after one another.
Run: uv run python scripts/measure_load.py [warm runs]
"""

import asyncio
import dataclasses
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

from omp_local_live.backend import LlamaServer
from omp_local_live.config import load_config


async def load_seconds(backend_cfg) -> float:
    server = LlamaServer(backend_cfg)
    try:
        await server.start()
        return server.load_seconds
    finally:
        await server.stop()


async def main(runs: int) -> None:
    cfg = load_config()
    b = cfg.backend
    cold_root = Path(tempfile.mkdtemp(prefix="cold-", dir=b.models_dir))
    try:
        (cold_root / b.repo_name).mkdir(parents=True)
        for path in (b.model_path, b.mmproj_path):
            subprocess.run(["ditto", "--nocache", str(path), str(cold_root / b.repo_name / path.name)], check=True)
        cold = await load_seconds(dataclasses.replace(b, models_dir=cold_root))
    finally:
        shutil.rmtree(cold_root)
    warm = [await load_seconds(b) for _ in range(runs)]
    print(f"model: {b.model}:{b.quant}")
    print(f"cold load: {cold:.2f} s")
    print(f"warm load: median {statistics.median(warm):.2f} s over {runs} runs ({', '.join(f'{w:.2f}' for w in warm)})")


if __name__ == "__main__":
    asyncio.run(main(int(sys.argv[1]) if len(sys.argv) > 1 else 3))
