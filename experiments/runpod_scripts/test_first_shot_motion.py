import asyncio
from datetime import datetime
from pathlib import Path

from veriframe.config import load_config
from veriframe.schema import ShotList
from veriframe.backends.comfy import ComfyWorkerPool
from veriframe.jobs import production_lease

async def main():
    ep = Path("workspace/shows/hex_west/ep01")
    image = ep / "renders/ep01_sc01_sh01/f6b87fc0bbebff7e/candidate_2.png"
    if not image.is_file():
        raise SystemExit(f"Missing selected frame: {image}")

    plan = ShotList.model_validate_json((ep / "shot_list.json").read_text())
    shot = plan.shots[0].model_copy(deep=True)
    if shot.shot_id != "ep01_sc01_sh01":
        raise SystemExit("Unexpected first shot; nothing rendered.")

    shot.duration_sec = 5.0
    shot.camera_motion = "Locked camera, fixed composition"
    shot.motion_prompt = (
        "Caleb sits silently with his lips gently pressed together. "
        "His mouth stays closed and motionless throughout the entire shot. "
        "His jaw and head remain still. His arms rest on his knees. "
        "Only very subtle breathing moves his shoulders. "
        "Rain falls behind him. The wooden structure remains rigid. "
        "The camera remains completely fixed in one continuous shot."
    )

    folder = ep / "motion_tests" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True)
    output = folder / "motion_test.mp4"
    (folder / "shot_spec.json").write_text(shot.model_dump_json(indent=2))

    pool = ComfyWorkerPool(
        load_config("configs/runpod.yaml"),
        worker_urls=["http://127.0.0.1:8188"],
    )
    print("Rendering five-second motion test.", flush=True)
    await pool.animate_shot(shot, image, output, seed=9101)
    print("COMPLETE:", output, flush=True)
    print(
        "OPEN: https://joc4mnx3a01xc0-8000.proxy.runpod.net/media/"
        + output.relative_to("workspace").as_posix(),
        flush=True,
    )

with production_lease():
    asyncio.run(main())
