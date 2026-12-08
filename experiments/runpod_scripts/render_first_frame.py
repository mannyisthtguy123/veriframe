import asyncio
from pathlib import Path
from veriframe.config import load_config
from veriframe.jobs import production_lease
from veriframe.production import render_episode

async def main():
    result = await render_episode(
        load_config("configs/runpod.yaml"),
        Path("workspace/shows/hex_west"),
        "ep01",
        worker_urls=[
            "http://127.0.0.1:8188",
            "http://127.0.0.1:8189",
        ],
        tts_url="http://127.0.0.1:8020",
        mode="frame",
        progress=lambda message: print(message, flush=True),
    )
    print("FIRST-FRAME TEST COMPLETE:", result, flush=True)
    if result:
        print(
            "OPEN: https://joc4mnx3a01xc0-8000.proxy.runpod.net/media/"
            + Path(result).relative_to("workspace").as_posix(),
            flush=True,
        )

with production_lease():
    asyncio.run(main())
