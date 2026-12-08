from __future__ import annotations

import re
from pathlib import Path
from ollama import AsyncClient
from pydantic import BaseModel, ConfigDict, Field
from veriframe.config import RunPodConfig
from veriframe.db import StateDB, hash_payload
from veriframe.schema import EpisodeScript, SceneBeat, ShotList, ShotSpec, ShowBible
from veriframe.stages.storyboard_sheet import format_shot_template

class DirectorShot(ShotSpec):
    model_config = ConfigDict(extra="forbid")
    render_tier: str = Field(..., pattern="^(workhorse|hero)$")
    characters_present: list[str] = Field(...)
    speaker_id: str | None = Field(...)
    dialogue_text: str | None = Field(...)


class SceneShots(BaseModel):
    model_config = ConfigDict(extra="forbid")
    shots: list[DirectorShot]

SYSTEM_DIRECTOR = """Convert a scene into a continuous cinematic shot sequence.
Preserve EVERY spoken word in original order with the correct speaker. You may split
one line at a natural phrase boundary across adjacent shots, but never paraphrase it.
One speaker per shot; non-speaking characters can remain visible. Favor 5-10 second
holds, with 2-4 second inserts only when motivated. Do not cut after every sentence.
Use 1.5-12 seconds per shot; estimate speech at 2 words/second plus 0.35s breathing room.
Total shot duration must match the scene budget within 3 seconds.
A visual_prompt describes ONE starting frame: framing, subject positions, a visible
physical action, props, setting and light. No internal monologue, panel grids or collages.
Use motion_prompt for modest motion that can plausibly start from that frame.
Maintain camera axis, eyelines, prop positions and wardrobe. continue_previous_shot is
true ONLY for the same camera/setup continuing action, false for shot/reverse-shot or
new compositions. Use workhorse for dialogue; hero for motivated action, not every wide.
Every shot MUST include characters_present, speaker_id, dialogue_text, and render_tier.
For speech, put the exact spoken text in dialogue_text and the bible ID in speaker_id.
For silent shots explicitly use speaker_id: null and dialogue_text: null.
Dialogue embedded in visual_prompt or motion_prompt does NOT count as spoken dialogue.
render_tier is workhorse or hero. camera_motion is physical camera movement such as
static or slow push-in, NEVER workhorse or hero. Use exact lowercase IDs from the bible.
Cover the ENTIRE scene duration with enough shots, including motivated silent action.
For example a 30-second scene needs at least 3 shots because each shot is at most 12s.
Never force a fixed shot count. Return SceneShots JSON."""


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold())



def fit_scene_timing(scene, shots):
    if not shots:
        return
    durations = [
        max(1.5, len((s.dialogue_text or "").split()) / 2 + 0.35)
        for s in shots
    ]
    for shot, seconds in zip(shots, durations):
        if seconds > 12:
            raise ValueError(
                f"Split dialogue in {shot.shot_id} across adjacent shots: "
                f"speech needs {seconds:.2f}s; maximum is 12s. Preserve every word."
            )
    target = scene.target_duration_sec
    if sum(durations) > target + 1e-6:
        raise ValueError(
            f"Speech and minimum holds need {sum(durations):.2f}s; "
            f"scene budget is {target}s. Reduce unnecessary shot divisions."
        )
    if target > 12 * len(shots):
        raise ValueError(
            f"Add motivated shots to cover {target}s within the 12s shot limit."
        )
    remaining = target - sum(durations)
    while remaining > 1e-8:
        available = [i for i, d in enumerate(durations) if d < 12 - 1e-9]
        if not available:
            raise ValueError("Cannot fit scene duration within shot limits")
        share = remaining / len(available)
        for i in available:
            addition = min(share, 12 - durations[i])
            durations[i] += addition
            remaining -= addition
    for shot, seconds in zip(shots, durations):
        shot.duration_sec = seconds

def validate_scene_shots(scene: SceneBeat, shots: list[ShotSpec], bible: ShowBible) -> None:
    if not shots:
        raise ValueError("No shots returned")
    canonical = {}
    for character in bible.characters:
        key = character.character_id.strip().casefold()
        if key in canonical:
            raise ValueError(f"Ambiguous character ID: {character.character_id!r}")
        canonical[key] = character.character_id
    for shot in shots:
        if shot.speaker_id is not None:
            shot.speaker_id = canonical.get(shot.speaker_id.strip().casefold(), shot.speaker_id)
        shot.characters_present = [canonical.get(c.strip().casefold(), c)
                                   for c in shot.characters_present]
        if shot.camera_motion.strip().casefold() in {"workhorse", "hero"}:
            raise ValueError("camera_motion must describe camera movement; put workhorse/hero in render_tier.")
    expected = [(d.speaker_id, w) for d in scene.dialogue for w in _words(d.text)]
    actual = [(s.speaker_id, w) for s in shots for w in _words(s.dialogue_text or "")]
    if expected != actual:
        expected_lines = [(d.speaker_id, d.text) for d in scene.dialogue]
        actual_lines = [(s.speaker_id, s.dialogue_text) for s in shots]
        raise ValueError(
            f"Dialogue mismatch. Required ordered (speaker_id, dialogue_text): {expected_lines!r}. "
            f"Received: {actual_lines!r}. Put speech in dialogue_text, not motion_prompt; "
            f"preserve all words and speakers. Also cover {scene.target_duration_sec}s."
        )
    allowed = {c.character_id for c in bible.characters}
    for shot in shots:
        if not set(shot.characters_present) <= allowed:
            raise ValueError("Unknown visible character")
        if shot.dialogue_text and shot.speaker_id not in allowed:
            raise ValueError("Unknown speaker")
        if len((shot.dialogue_text or "").split()) / 2 + 0.35 > shot.duration_sec + 0.5:
            raise ValueError(f"Dialogue exceeds the planned duration of {shot.shot_id}")
    duration = sum(s.duration_sec for s in shots)
    if abs(duration - scene.target_duration_sec) > 3:
        raise ValueError(f"Shots total {duration}s; scene budget is {scene.target_duration_sec}s")


async def direct_episode(cfg: RunPodConfig, bible: ShowBible, script: EpisodeScript,
                         output_dir: str | Path, db: StateDB, concurrency: int = 1) -> ShotList:
    client = AsyncClient(host=cfg.ollama_url)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    shots: list[ShotSpec] = []
    for index, scene in enumerate(script.scenes, 1):
        (out / ".status").write_text(f"Directing scene {index}/{len(script.scenes)}")
        messages = [{"role": "system", "content": SYSTEM_DIRECTOR}, {"role": "user", "content":
            f"Bible: {bible.model_dump_json()}\nScene: {scene.model_dump_json()}\n"
            f"Previous shots: {[s.model_dump() for s in shots[-2:]]}\n"
            f"Required output JSON schema: {SceneShots.model_json_schema()}"}]
        for attempt in range(3):
            response = await client.chat(model=cfg.models.director, think=False, keep_alive=0,
                messages=messages, format=SceneShots.model_json_schema(),
                options={"temperature": 0.35, "num_ctx": 24576, "num_predict": 10000})
            raw = response.message.content or ""
            (out / f"director_scene_{index}_attempt_{attempt+1}.txt").write_text(raw)
            try:
                group = SceneShots.model_validate_json(raw).shots
                fit_scene_timing(scene, group)
                validate_scene_shots(scene, group, bible)
                break
            except ValueError as exc:
                if attempt == 2:
                    raise ValueError(f"Director validation failed for {scene.scene_id}: {exc}") from exc
                messages.extend([{"role": "assistant", "content": raw},
                                 {"role": "user", "content": f"Correct the complete scene shot list: {exc}"}])
        for number, shot in enumerate(group, 1):
            shot.shot_id = f"{script.episode_id}_sc{index:02d}_sh{number:02d}"
            shot.scene_id = scene.scene_id
            if number == 1:
                shot.continue_previous_shot = False
            shot.visual_prompt = format_shot_template(shot, scene, bible)
            shot.negative_prompt = ", ".join(filter(None, [bible.negative_prompt,
                shot.negative_prompt, "panels, grid, collage, split screen, borders, text"]))
        shots.extend(group)
    result = ShotList(episode_id=script.episode_id, shots=shots)
    total = sum(s.duration_sec for s in shots)
    if not cfg.render.min_episode_seconds <= total <= cfg.render.max_episode_seconds:
        raise ValueError(f"Shot plan is {total:.1f}s, outside 240-300s; revise the scene budgets.")
    # Drop obsolete rows only after the entire replacement plan validates.
    with db._connect() as conn:
        obsolete = [row["shot_id"] for row in conn.execute(
            "SELECT shot_id FROM shots WHERE episode_id=?", (script.episode_id,))
            if row["shot_id"] not in {s.shot_id for s in shots}]
        for shot_id in obsolete:
            conn.execute("DELETE FROM defect_attempts WHERE shot_id=?", (shot_id,))
            conn.execute("DELETE FROM shots WHERE shot_id=?", (shot_id,))
    for shot in shots:
        db.upsert_shot(shot.shot_id, script.episode_id, shot.scene_id,
                       hash_payload(shot.model_dump()), shot.duration_sec)
    (out / "shot_list.json").write_text(result.model_dump_json(indent=2))
    (out / ".status").unlink(missing_ok=True)
    return result
