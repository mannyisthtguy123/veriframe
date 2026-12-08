from __future__ import annotations

import asyncio
import copy
import json
import math
import time
import random
import uuid
from pathlib import Path
from typing import Any
import httpx

from veriframe.config import RunPodConfig
from veriframe.schema import ShotSpec


def _inject_placeholders(node: Any, replacements: dict[str, Any]) -> Any:
    """Recursively substitute __KEY__ tokens while preserving int/float JSON types."""
    if isinstance(node, dict):
        return {k: _inject_placeholders(v, replacements) for k, v in node.items()}
    if isinstance(node, list):
        return [_inject_placeholders(item, replacements) for item in node]
    if isinstance(node, str):
        if node in replacements:
            return replacements[node]
        out = node
        for key, val in replacements.items():
            if key in out:
                out = out.replace(key, str(val))
        return out
    return node


class ComfyWorkerPool:
    """Async ComfyUI client supporting parallel RunPod endpoints and workflow templates."""

    def __init__(
        self,
        cfg: RunPodConfig,
        worker_urls: list[str] | None = None,
        workflows_dir: str | Path = "workflows",
    ) -> None:
        self.cfg = cfg
        urls = [u.rstrip("/") for u in (worker_urls or []) if u.strip()]
        if not urls:
            urls = [cfg.comfy_url.rstrip("/")]
            # Auto-include local second GPU ComfyUI worker (:8189) if listening
            import socket
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.settimeout(0.2)
                if "127.0.0.1:8189" not in urls and sock.connect_ex(("127.0.0.1", 8189)) == 0:
                    urls.append("http://127.0.0.1:8189")
        self.urls = urls
        self.workflows_dir = Path(workflows_dir)
        self._sem = asyncio.Semaphore(1)
        self._rr_index = 0
        self._client_id = str(uuid.uuid4())

    def _next_url(self) -> str:
        url = self.urls[self._rr_index % len(self.urls)]
        self._rr_index += 1
        return url

    def _load_workflow(self, filename: str) -> dict[str, Any]:
        path = self.workflows_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"ComfyUI workflow template missing: {path}")
        return json.loads(path.read_text(encoding="utf-8"))

    async def _upload_image(
        self, client: httpx.AsyncClient, base_url: str, local_path: str | Path
    ) -> str:
        path = Path(local_path)
        for attempt in range(5):
            try:
                with path.open("rb") as f:
                    files = {"image": (path.name, f, "image/png")}
                    data = {"overwrite": "true"}
                    resp = await client.post(f"{base_url}/upload/image", files=files, data=data)
                    resp.raise_for_status()
                    return resp.json()["name"]
            except httpx.ConnectError:
                if attempt == 4:
                    raise
                await asyncio.sleep(2.0)
        raise RuntimeError(f"Failed to upload {path} to {base_url}")

    async def _run_graph(
        self,
        workflow: dict[str, Any],
        output_path: str | Path,
        poll_interval: float = 0.75,
        timeout_sec: float = 7200.0,
        local_images: dict[str, str | Path] | None = None,
    ) -> Path:
        async with self._sem:
            base_url = self._next_url()
            async with httpx.AsyncClient(timeout=60.0) as client:
                for token, path in (local_images or {}).items():
                    uploaded = await self._upload_image(client, base_url, path)
                    workflow = _inject_placeholders(workflow, {token: uploaded})
                res = await client.post(
                    f"{base_url}/prompt",
                    json={"prompt": workflow, "client_id": self._client_id},
                )
                res.raise_for_status()
                prompt_id = res.json()["prompt_id"]

                deadline = time.monotonic() + timeout_sec
                history_entry: dict[str, Any] | None = None
                try:
                    while time.monotonic() < deadline:
                        await asyncio.sleep(poll_interval)
                        hist_res = await client.get(f"{base_url}/history/{prompt_id}")
                        hist_res.raise_for_status()
                        payload = hist_res.json()
                        if prompt_id in payload:
                            history_entry = payload[prompt_id]
                            break
                    if history_entry is None:
                        raise TimeoutError(f"ComfyUI job {prompt_id} timed out")
                    if history_entry.get("status", {}).get("status_str") == "error":
                        raise RuntimeError(f"ComfyUI failed: {history_entry.get('status')}")
                except BaseException:
                    # Cancel only this request, not other users' queued work.
                    await client.post(f"{base_url}/queue", json={"delete": [prompt_id]})
                    queue = (await client.get(f"{base_url}/queue")).json()
                    if any(job[1] == prompt_id for job in queue.get("queue_running", [])):
                        await client.post(f"{base_url}/interrupt")
                    raise

                artifact: dict[str, str] | None = None
                for node_out in history_entry.get("outputs", {}).values():
                    for media_key in ("gifs", "videos", "images"):
                        items = node_out.get(media_key)
                        if items:
                            artifact = next((item for item in items
                                if Path(item.get("filename", "")).suffix.lower() == Path(output_path).suffix.lower()), None)
                            if artifact:
                                break
                    if artifact:
                        break

                if artifact is None:
                    status_info = history_entry.get("status", {}).get("messages", [])
                    raise RuntimeError(
                        f"ComfyUI job {prompt_id} produced no media outputs (status={status_info})"
                    )

                file_res = await client.get(
                    f"{base_url}/view",
                    params={
                        "filename": artifact["filename"],
                        "subfolder": artifact.get("subfolder", ""),
                        "type": artifact.get("type", "output"),
                    },
                )
                file_res.raise_for_status()

                dest = Path(output_path)
                dest.parent.mkdir(parents=True, exist_ok=True)
                temporary = dest.with_suffix(dest.suffix + ".part")
                temporary.write_bytes(file_res.content)
                temporary.replace(dest)
                if self.cfg.render.release_comfy_memory:
                    freed = await client.post(f"{base_url}/free", json={
                        "unload_models": True, "free_memory": True})
                    freed.raise_for_status()
                return dest

    async def render_keyframe(
        self,
        shot: ShotSpec,
        output_path: str | Path,
        seed: int | None = None,
    ) -> Path:
        raw = self._load_workflow("keyframe.json")
        wf = _inject_placeholders(
            copy.deepcopy(raw),
            {
                "__MODEL__": self.cfg.models.image_gen,
                "__PROMPT__": shot.visual_prompt,
                "__NEGATIVE_PROMPT__": shot.negative_prompt,
                "__WIDTH__": self.cfg.render.width,
                "__HEIGHT__": self.cfg.render.height,
                "__SEED__": seed if seed is not None else random.randint(1, 2**31 - 1),
            },
        )
        return await self._run_graph(wf, output_path)


    async def render_storyboard_sheet(
        self,
        prompt: str,
        negative_prompt: str,
        output_path: str | Path,
        seed: int | None = None,
    ) -> Path:
        raw = self._load_workflow("keyframe.json")
        wf = _inject_placeholders(
            copy.deepcopy(raw),
            {
                "__MODEL__": self.cfg.models.image_gen,
                "__PROMPT__": prompt,
                "__NEGATIVE_PROMPT__": negative_prompt,
                "__WIDTH__": 960,
                "__HEIGHT__": 1080,
                "__SEED__": seed if seed is not None else random.randint(1, 2**31 - 1),
            },
        )
        return await self._run_graph(wf, output_path)

    async def render_conditioned_keyframe(
        self,
        shot: ShotSpec,
        reference_image_path: str | Path,
        output_path: str | Path,
        denoise: float = 0.62,
        seed: int | None = None,
    ) -> Path:
        """Generate a keyframe anchored to a previous clip's exit frame or character sheet."""
        raw = self._load_workflow("keyframe_continuity.json")
        wf = _inject_placeholders(
            copy.deepcopy(raw),
            {
                "__MODEL__": self.cfg.models.image_gen,

                "__PROMPT__": shot.visual_prompt,
                "__NEGATIVE_PROMPT__": shot.negative_prompt,
                "__WIDTH__": self.cfg.render.width,
                "__HEIGHT__": self.cfg.render.height,
                "__DENOISE__": max(0.35, min(0.82, float(denoise))),
                "__SEED__": seed if seed is not None else random.randint(1, 2**31 - 1),
            },
        )
        return await self._run_graph(wf, output_path, local_images={"__REF_IMAGE__": reference_image_path})

    async def inpaint_region(
        self,
        image_path: Path,
        mask_path: Path,
        repair_prompt: str,
        denoise: float,
        attempt_num: int,
        output_dir: str | Path = "workspace/repairs",
    ) -> Path:
        """Matches critic.py InpaintCallback signature for surgical bbox repair."""
        raw = self._load_workflow("inpaint_recovery.json")
        wf = _inject_placeholders(
            copy.deepcopy(raw),
            {
                "__MODEL__": self.cfg.models.image_gen,


                "__PROMPT__": repair_prompt,
                "__DENOISE__": denoise,
                "__SEED__": random.randint(1, 2**31 - 1),
            },
        )
        out_path = Path(output_dir) / f"{image_path.stem}_repair{attempt_num}.png"
        return await self._run_graph(wf, out_path, local_images={"__IMAGE__": image_path, "__MASK__": mask_path})

    async def animate_shot(
        self,
        shot: ShotSpec,
        keyframe_path: str | Path,
        output_path: str | Path,
        seed: int | None = None,
    ) -> Path:
        """Route 'workhorse' shots to LTX-2.5 and 'hero' shots to Wan 2.2."""
        is_hero = shot.render_tier == "hero"
        wf_name = "animate_hero.json" if is_hero else "animate_workhorse.json"
        model_name = self.cfg.models.video_hero if is_hero else self.cfg.models.video_workhorse
        anim_fps = 16 if is_hero else self.cfg.render.fps
        anim_w = 960 if is_hero else self.cfg.render.width
        anim_h = 544 if is_hero else self.cfg.render.height
        if shot.duration_sec > self.cfg.render.segment_seconds + 0.001:
            raise ValueError("Long shots must be rendered as sequential continuation segments.")
        stride = 4 if is_hero else 8
        frame_count = stride * math.ceil(shot.duration_sec * anim_fps / stride) + 1

        raw = self._load_workflow(wf_name)
        motion_prompt = f"{shot.camera_motion}. {shot.motion_prompt}"
        wf = _inject_placeholders(
            copy.deepcopy(raw),
            {
                "__MODEL__": model_name,

                "__PROMPT__": motion_prompt,
                "__NEGATIVE_PROMPT__": shot.negative_prompt,
                "__WIDTH__": anim_w,
                "__HEIGHT__": anim_h,
                "__FRAMES__": frame_count,
                "__FPS__": anim_fps,
                "__SEED__": seed if seed is not None else random.randint(1, 2**31 - 1),
            },
        )
        return await self._run_graph(wf, output_path, local_images={"__IMAGE__": keyframe_path})
