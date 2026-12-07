from __future__ import annotations
from veriframe.stages.storyboard_sheet import LOCKED_NEGATIVE, format_shot_template
import re

import asyncio
import json
from pathlib import Path
from ollama import AsyncClient
from pydantic import BaseModel

from veriframe.config import RunPodConfig
from veriframe.db import StateDB, hash_payload
from veriframe.schema import EpisodeScript, SceneBeat, ShotList, ShotSpec, ShowBible


class SceneShots(BaseModel):
    shots: list[ShotSpec]


SYSTEM_DIRECTOR = """You are an anime episode director and storyboard artist converting a dialogue scene into an executable camera shot list.
Rules:
- Every shot MUST have duration_sec between 2.0 and 6.0 seconds.
- Break long dialogue lines across shot/reverse-shot cuts (over_shoulder, medium, close_up) so only ONE character speaks per close-up for clean lip-sync.
- Insert brief 2.0-3.0s reaction shots, screen/terminal inserts, or wide establishing shots between dialogue lines so pacing feels like real broadcast anime.
- Set render_tier='workhorse' for standard dialogue, lip-sync, and subtle camera moves (85% of shots).
- Set render_tier='hero' ONLY for complex full-body action, dramatic wide establishing shots, or visual climax moments (15% of shots).
- Include each visible character's exact visual_description keywords and LoRA trigger name in visual_prompt so the keyframe model keeps them on-model."""


async def _direct_scene_once(
    sem: asyncio.Semaphore,
    client: AsyncClient,
    model: str,
    bible: ShowBible,
    scene: SceneBeat,
    scene_index: int,
) -> list[ShotSpec]:
    async with sem:
        char_lookup = {
            c.character_id: {
                "name": c.name,
                "visual_description": c.visual_description,
                "lora_name": c.lora_name,
            }
            for c in bible.characters
        }
        prompt = f"""Show Visual Style: {bible.style_prompt}
Base Negative Prompt: {bible.negative_prompt}
Character Bible:
{json.dumps(char_lookup, indent=2)}

Scene ({scene.scene_id}):
Location: {scene.location}
Lighting: {scene.lighting}
Summary: {scene.summary}
Dialogue:
{json.dumps([d.model_dump() for d in scene.dialogue], indent=2)}

Break this scene into sequential shots. Format shot_id as 'sc{scene_index:02d}_sh01', 'sc{scene_index:02d}_sh02', etc.
Ensure every dialogue line from the scene is assigned to a shot's dialogue_text and speaker_id."""

        response = await client.chat(
            think=False,
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_DIRECTOR},
                {"role": "user", "content": prompt},
                {"role": "user", "content": "IMPORTANT: Output strictly 3 to 4 shots for this scene. Keep each visual_prompt strictly 15-24 words of concrete visual tags ONLY (who, action, 1880s setting, lighting) from the script—NO prose essays or style boilerplate and NEVER repeat words or comma-separated tags."},
            ],
            format=SceneShots.model_json_schema(),
            options={"temperature": 0.4, "repeat_penalty": 1.25, "num_ctx": 16384, "num_predict": 3072},
        )
        parsed = SceneShots.model_validate_json(response.message.content)

        # Enforce Show Bible style & negative prompt consistently on every shot
        for shot in parsed.shots:
            if bible.style_prompt not in shot.visual_prompt:
                shot.visual_prompt = " ".join(re.sub(r"(creating|showcasing|effectively|maintaining|ensuring|enhancing|conveying)\\b.*", "", shot.visual_prompt, flags=re.I).split()[:20])
            if bible.negative_prompt and bible.negative_prompt not in shot.negative_prompt:
                shot.negative_prompt = (
                    f"{bible.negative_prompt}, {shot.negative_prompt}".strip(", ")
                )
        for sh in parsed.shots:
            sh.visual_prompt = format_shot_template(sh, scene, bible)
            sh.negative_prompt = LOCKED_NEGATIVE
    return parsed.shots


async def _direct_scene(*args, **kwargs):
    last_err = None
    for attempt in range(1, 4):
        try:
            return await _direct_scene_once(*args, **kwargs)
        except Exception as exc:
            last_err = exc
            print(f"  [retry {attempt}/3] Scene JSON error: {exc}", flush=True)
    raise last_err


async def direct_episode(
    cfg: RunPodConfig,
    bible: ShowBible,
    script: EpisodeScript,
    output_dir: str | Path,
    db: StateDB,
    concurrency: int = 2,
) -> ShotList:
    client = AsyncClient(host=cfg.ollama_url)
    sem = asyncio.Semaphore(concurrency)
    total_sc = len(script.scenes)
    out_path = Path(output_dir) / "shot_list.json"
    status_file = Path(output_dir) / ".status"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    status_file.write_text(f"Directing scene 0/{total_sc}...", encoding="utf-8")
    by_idx: dict[int, list[ShotSpec]] = {}

    async def _run_one(idx: int, scene) -> None:
        shots = await _direct_scene(sem, client, cfg.models.director, bible, scene, idx)
        by_idx[idx] = shots
        ordered = [s for i in sorted(by_idx) for s in by_idx[i]]
        for s in shots:
            db.upsert_shot(
                shot_id=s.shot_id,
                episode_id=script.episode_id,
                scene_id=s.scene_id,
                prompt_hash=hash_payload(s.model_dump()),
                duration_sec=s.duration_sec,
            )
        out_path.write_text(ShotList(episode_id=script.episode_id, shots=ordered).model_dump_json(indent=2), encoding="utf-8")
        msg = f"Directing scene {len(by_idx)}/{total_sc} ({len(ordered)} shots ready)..."
        print(msg, flush=True)
        status_file.write_text(msg, encoding="utf-8")

    await asyncio.gather(*[_run_one(i, sc) for i, sc in enumerate(script.scenes, start=1)])
    status_file.unlink(missing_ok=True)
    return ShotList.model_validate_json(out_path.read_text(encoding="utf-8"))
