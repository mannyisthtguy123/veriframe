from __future__ import annotations

from pathlib import Path
from ollama import AsyncClient
from veriframe.config import RunPodConfig
from veriframe.schema import EpisodeScript, ShowBible, WorkLogEntry

SYSTEM_WRITER = """Write a coherent short anime story from the user's story brief and show bible.
The brief may be fiction, not a developer work log: honor its setting and characters.
Start in the story, establish a clear desire and obstacle, escalate causally, and end
with a payoff and a short closing beat. No opening montage or separate credits scenes.
Use 5-7 scenes, reusing locations and screen direction. Avoid abrupt jumps and exposition.
Use only supplied speaker IDs. Natural dialogue, restrained reaction beats, visible
physical actions, consistent props and wardrobe. Each scene has a target_duration_sec.
Plan around 120 spoken words per minute, leaving 15-25 percent for action and pauses.
The sum of scene durations MUST match the requested runtime. Return EpisodeScript JSON."""


def validate_script(script: EpisodeScript, bible: ShowBible, episode_id: str, target: float) -> None:
    if script.episode_id != episode_id or not 5 <= len(script.scenes) <= 7:
        raise ValueError("Use the requested episode_id and 5-7 complete scenes.")
    ids = [s.scene_id for s in script.scenes]
    if len(ids) != len(set(ids)):
        raise ValueError("Scene IDs must be unique.")
    allowed = {c.character_id for c in bible.characters}
    canonical = {}
    for character_id in allowed:
        key = character_id.strip().casefold()
        if key in canonical:
            raise ValueError(f"Ambiguous character IDs: {canonical[key]!r}, {character_id!r}")
        canonical[key] = character_id
    for scene in script.scenes:
        for line in scene.dialogue:
            key = line.speaker_id.strip().casefold()
            if key not in canonical:
                raise ValueError(
                    f"Unknown speaker {line.speaker_id!r} in {scene.scene_id}; "
                    f"allowed IDs: {sorted(allowed)}"
                )
            line.speaker_id = canonical[key]
        words = sum(len(d.text.split()) for d in scene.dialogue)
        if words / 2.0 > scene.target_duration_sec * 0.95:
            raise ValueError(f"Too much dialogue for {scene.scene_id}; leave breathing room.")
    duration = sum(s.target_duration_sec for s in script.scenes)
    if abs(duration - target) > 3:
        raise ValueError(f"Scene durations total {duration}s; requested {target}s.")


async def write_episode_script(cfg: RunPodConfig, bible: ShowBible, work_log: WorkLogEntry,
                               episode_id: str, output_dir: str | Path,
                               prior_recap: str = "") -> EpisodeScript:
    client = AsyncClient(host=cfg.ollama_url)
    target = work_log.target_runtime_minutes * 60
    prompt = (f"Episode ID: {episode_id}. Runtime: {target} seconds.\n"
              f"Show bible:\n{bible.model_dump_json()}\n"
              f"Story brief:\n{work_log.model_dump_json()}\nPrior recap: {prior_recap}")
    messages = [{"role": "system", "content": SYSTEM_WRITER},
                {"role": "user", "content": prompt}]
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        response = await client.chat(
            model=cfg.models.scriptwriter, think=False, keep_alive=0,
            messages=messages, format=EpisodeScript.model_json_schema(),
            options={"temperature": 0.55, "num_ctx": 24576, "num_predict": 10000},
        )
        raw = response.message.content or ""
        (out / f"script_draft_{attempt+1}.txt").write_text(raw)
        try:
            script = EpisodeScript.model_validate_json(raw)
            validate_script(script, bible, episode_id, target)
            break
        except ValueError as exc:
            if attempt == 2:
                raise ValueError(f"Script validation failed; drafts saved: {exc}") from exc
            messages.extend([{"role": "assistant", "content": raw},
                             {"role": "user", "content": f"Revise the full script: {exc}"}])
    (out / "episode_script.json").write_text(script.model_dump_json(indent=2))
    return script
