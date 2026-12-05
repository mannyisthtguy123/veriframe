from __future__ import annotations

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


async def _direct_scene(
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
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_DIRECTOR},
                {"role": "user", "content": prompt},
            ],
            format=SceneShots.model_json_schema(),
            options={"temperature": 0.5},
        )
        parsed = SceneShots.model_validate_json(response.message.content)

        # Enforce Show Bible style & negative prompt consistently on every shot
        for shot in parsed.shots:
            if bible.style_prompt not in shot.visual_prompt:
                shot.visual_prompt = f"{bible.style_prompt}, {shot.visual_prompt}"
            if bible.negative_prompt and bible.negative_prompt not in shot.negative_prompt:
                shot.negative_prompt = (
                    f"{bible.negative_prompt}, {shot.negative_prompt}".strip(", ")
                )
        return parsed.shots


async def direct_episode(
    cfg: RunPodConfig,
    bible: ShowBible,
    script: EpisodeScript,
    output_dir: str | Path,
    db: StateDB,
    concurrency: int = 4,
) -> ShotList:
    client = AsyncClient(host=cfg.ollama_url)
    sem = asyncio.Semaphore(concurrency)

    tasks = [
        _direct_scene(sem, client, cfg.models.director, bible, scene, idx)
        for idx, scene in enumerate(script.scenes, start=1)
    ]
    scene_shot_groups = await asyncio.gather(*tasks)

    all_shots: list[ShotSpec] = []
    for group in scene_shot_groups:
        all_shots.extend(group)

    # Register every shot in SQLite with a deterministic prompt hash for incremental re-renders
    for shot in all_shots:
        db.upsert_shot(
            shot_id=shot.shot_id,
            episode_id=script.episode_id,
            scene_id=shot.scene_id,
            prompt_hash=hash_payload(shot.model_dump()),
            duration_sec=shot.duration_sec,
        )

    shot_list = ShotList(episode_id=script.episode_id, shots=all_shots)
    out_path = Path(output_dir) / "shot_list.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(shot_list.model_dump_json(indent=2), encoding="utf-8")
    return shot_list