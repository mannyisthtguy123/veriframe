import asyncio
from pathlib import Path
from PIL import Image
from veriframe.config import load_config
from veriframe.backends.comfy import ComfyWorkerPool
from veriframe.stages.critic import build_feathered_mask
from veriframe.jobs import production_lease

async def main():
    ep = Path("workspace/shows/hex_west/ep01")
    image = ep / "scene_recovery/S01/targeted_removal/candidate.png"
    out = ep / "scene_recovery/S01/wall_style_repair"
    out.mkdir(parents=True, exist_ok=True)
    result = out / "candidate.png"

    if result.exists():
        print("Existing repair preserved:", result, flush=True)
    else:
        with Image.open(image) as im:
            width, height = im.size

        # Right foreground figure in this specific candidate.
        box = [
            round(width * 0.60),
            0,
            width,
            height,
        ]
        mask = out / "removal_mask.png"
        build_feathered_mask(image, box, mask, pad_ratio=0)

        cfg = load_config("configs/runpod.yaml")
        pool = ComfyWorkerPool(
            cfg, worker_urls=["http://127.0.0.1:8188"]
        )
        print("Matching right wall to anime style; keep terminal open.", flush=True)
        produced = await pool.inpaint_region(
            image, mask,
            "anime screencap, simple flat cel-shaded wooden wall beside a doorway, "
            "broad smooth brown boards, sparse drawn lines, soft amber shading, "
            "1880s western saloon interior, anime background, "
            "uniform hand-painted anime background, no realistic wood grain, no photographic texture, no lamp, no added objects, "
            "unoccupied background, no person, no face, no body, "
            "no silhouette, no clothing",
            0.80, 1, out,
        )
        result.write_bytes(Path(produced).read_bytes())

    print(
        "OPEN: https://joc4mnx3a01xc0-8000.proxy.runpod.net/media/"
        + result.relative_to("workspace").as_posix(),
        flush=True,
    )

with production_lease():
    asyncio.run(main())
