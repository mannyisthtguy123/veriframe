from __future__ import annotations

import asyncio
import json
from pathlib import Path
from ollama import AsyncClient
from pydantic import BaseModel, Field

from veriframe.config import RunPodConfig
from veriframe.schema import EpisodeScript, SceneBeat, ShowBible, WorkLogEntry


class ActOutline(BaseModel):
    act_number: int
    act_title: str
    target_duration_sec: int
    beats: list[str] = Field(description="3 to 4 concrete story beats for this act")


class EpisodeOutline(BaseModel):
    episode_id: str
    title: str
    hook_summary: str
    acts: list[ActOutline]


class ActScenes(BaseModel):
    scenes: list[SceneBeat]


SYSTEM_OUTLINER = """You are the head anime showrunner adapting real developer/AI work logs into a 20-minute serialized anime episode for YouTube.
Rules:
- Total episode runtime is 20 minutes (~1,200 seconds).
- Structure into 4 acts: Act 1 (Cold Open Hook + Setup, ~240s), Act 2 (Escalation & First Breakage, ~360s), Act 3 (Deep Debugging / Chaos Spiral, ~360s), Act 4 (Breakthrough, Payoff & Episode Cliffhanger, ~240s).
- Open with an immediate high-stakes or comedic hook in the first 20 seconds so YouTube viewers stay locked in.
- Keep technical details grounded in the provided work log while heightening character banter and dramatic anime pacing."""

SYSTEM_SCENE_WRITER = """You are an anime scriptwriter writing sharp, fast-paced dialogue scenes from an act outline.
Rules:
- Write 3 to 4 distinct scenes for the given act (~75-90 seconds of dialogue and action per scene).
- Use ONLY character_ids defined in the Show Bible.
- Keep dialogue punchy, natural, and voice-actor friendly (avoid walls of exposition; break thoughts into rapid back-and-forth lines).
- Include clear delivery_cue tags (e.g., deadpan, panicked, smug, exhausted, hyped) for TTS voice synthesis."""


async def _generate_outline(
    client: AsyncClient,
    model: str,
    bible: ShowBible,
    work_log: WorkLogEntry,
    episode_id: str,
    prior_recap: str,
) -> EpisodeOutline:
    cast_summary = "\n".join(
        f"- {c.character_id} ({c.name}): {c.visual_description}" for c in bible.characters
    )
    prompt = f"""Show: {bible.title}
Episode ID: {episode_id}
Cast:
{cast_summary}

Prior Episode Recap: {prior_recap or "Series premiere."}

Work Log Input:
{work_log.model_dump_json(indent=2)}

Create the 4-act episode outline."""

    prompt += "\n\nSTRUCTURAL MANDATE: Write 18 to 20 rich, chronological scenes. Do NOT include an opening intro or OP sequence—start directly in the story in Scene 1. Develop all four characters (Caleb, Vance, Silas, Mara) with meaningful dialogue and emotional stakes. End the script with a dedicated 2-scene atmospheric Outro sequence (id prefix 'outro_') suitable for closing credits."
    response = await client.chat(
        think=False,
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_OUTLINER},
            {"role": "user", "content": prompt},
        ],
        format=EpisodeOutline.model_json_schema(),
        options={"temperature": 0.65, "num_ctx": 16384, "num_predict": 6144},
    )
    return EpisodeOutline.model_validate_json(response.message.content)


async def _expand_act(
    client: AsyncClient,
    model: str,
    bible: ShowBible,
    work_log: WorkLogEntry,
    outline: EpisodeOutline,
    act: ActOutline,
) -> list[SceneBeat]:
    cast_ids = [c.character_id for c in bible.characters]
    prompt = f"""Show: {bible.title} | Tone: {work_log.episode_tone}
Episode: {outline.title}
Allowed speaker_ids: {json.dumps(cast_ids)}

Act {act.act_number}: {act.act_title} (Target: {act.target_duration_sec}s)
Beats to cover:
{json.dumps(act.beats, indent=2)}

Raw Work Log Context:
{work_log.raw_notes_or_excerpts}

Write all scenes for Act {act.act_number}. Use scene_id format 'act{act.act_number}_sc01', 'act{act.act_number}_sc02', etc."""

    response = await client.chat(
        think=False,
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_SCENE_WRITER},
            {"role": "user", "content": prompt},
        ],
        format=ActScenes.model_json_schema(),
        options={"temperature": 0.65, "num_ctx": 16384, "num_predict": 6144},
    )
    parsed = ActScenes.model_validate_json(response.message.content)
    return parsed.scenes


async def write_episode_script(
    cfg: RunPodConfig,
    bible: ShowBible,
    work_log: WorkLogEntry,
    episode_id: str,
    output_dir: str | Path,
    prior_recap: str = "",
) -> EpisodeScript:
    client = AsyncClient(host=cfg.ollama_url)
    model = cfg.models.scriptwriter

    outline = await _generate_outline(client, model, bible, work_log, episode_id, prior_recap)

    # Expand all 4 acts concurrently into full dialogue scenes
    act_tasks = [
        _expand_act(client, model, bible, work_log, outline, act) for act in outline.acts
    ]
    act_scene_groups = await asyncio.gather(*act_tasks)

    all_scenes: list[SceneBeat] = []
    for group in act_scene_groups:
        all_scenes.extend(group)

    script = EpisodeScript(
        episode_id=episode_id,
        title=outline.title,
        hook_summary=outline.hook_summary,
        scenes=all_scenes,
    )

    out_path = Path(output_dir) / "episode_script.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(script.model_dump_json(indent=2), encoding="utf-8")
    return script