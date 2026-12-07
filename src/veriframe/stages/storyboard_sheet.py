from __future__ import annotations

import re
from typing import Any
from veriframe.schema import EpisodeScript, ShotSpec, ShowBible

LOCKED_STYLE = (
    "anime screencap, clean ink linework, semi-realistic proportions, "
    "subtle cel-shading, painterly atmospheric background, muted earthy palette"
)

LOCKED_NEGATIVE = (
    "school uniform, sailor collar, modern clothes, speech bubble, text, words, "
    "letters, numbers, 1990s retro anime, glossy highlights, 3d render, "
    "photorealistic, deformed hands, extra fingers, watermark"
)

CHAR_TAGS = {
    "caleb": "14yo frontier orphan boy, messy black hair, amber eyes, tattered brown duster coat",
    "vance": "tall witch hunter, wide-brim black hat, scarred jaw, dark trench coat, silver gauntlets",
    "silas": "grizzled older barkeep, handlebar mustache, white shirt sleeves, dark leather apron",
    "mara": "young saloon barmaid, dark hair bun, burgundy Victorian dress, white lace collar",
}


def clean_visual_words(text: str, max_words: int = 12) -> str:
    t = re.sub(r"anime screencap[^,]*,|clean ink linework[^,]*,|semi-realistic[^,]*,|subtle cel-shading[^,]*,|painterly atmospheric[^,]*,|muted earthy[^,]*,", "", text, flags=re.I)
    t = re.sub(r"(creating|showcasing|effectively|maintaining|ensuring|enhancing|significantly|improving|conveying|visualized)\b.*", "", t, flags=re.I)
    t = re.sub(r"[,.;:]+", " ", t)
    words = [w for w in t.split() if w.lower() not in {"subtle", "subtly", "area", "feel", "viewer"}]
    return " ".join(words[:max_words])


def format_shot_template(shot: ShotSpec, scene: Any, bible: ShowBible) -> str:
    """Deterministic shot template: [framing], [character], [unique action], [environment], [lighting]."""
    framing = f"{shot.framing.replace('_', ' ')} shot"
    raw = shot.visual_prompt.lower()
    who = ""
    for cid, tags in CHAR_TAGS.items():
        if cid in shot.characters_present or cid in raw:
            who = tags
            break

    loc_raw = getattr(scene, "location", None) or "1880s wooden saloon"
    light_raw = getattr(scene, "lighting", None) or "dim flickering lantern light"
    env = clean_visual_words(loc_raw, 4)
    light = clean_visual_words(light_raw, 4)

    # Strip duplicated location/character preamble to isolate the shot's unique visual beat
    cleaned = re.sub(r"^(wide|medium|close[ -]?up|over[ -]?the[ -]?shoulder)\s+shot[,\s]*", "", shot.visual_prompt, flags=re.I)
    for strip_phrase in (loc_raw, light_raw, "1880s frontier town", "Caleb fourteen-year-old frontier orphan boy messy black hair amber-gray eyes tattered"):
        cleaned = re.sub(re.escape(strip_phrase), "", cleaned, flags=re.I)
    action = clean_visual_words(cleaned, 10)
    if not action and shot.dialogue_text:
        action = clean_visual_words(shot.dialogue_text, 8)

    parts = [framing, who, action, env, light]
    return " ".join(", ".join(p for p in parts if p).split()[:26])


def build_shot_manga_storyboard_prompt(
    shot: ShotSpec,
    scene_shots: list[ShotSpec],
    script: EpisodeScript | None,
    bible: ShowBible,
) -> tuple[str, str]:
    """Deterministic <65-token 4-panel manga storyboard template for a single clip."""
    idx = next((i for i, s in enumerate(scene_shots) if s.shot_id == shot.shot_id), 0)
    prev_s = scene_shots[idx - 1] if idx > 0 else shot
    next_s = scene_shots[idx + 1] if idx + 1 < len(scene_shots) else shot
    after_s = scene_shots[idx + 2] if idx + 2 < len(scene_shots) else next_s

    p1 = clean_visual_words(prev_s.visual_prompt, 7)
    p2 = clean_visual_words(shot.visual_prompt, 8)
    p3 = clean_visual_words(next_s.visual_prompt, 7)
    p4 = clean_visual_words(after_s.visual_prompt, 7)

    prompt = (
        f"comic, 4 panels, 2x2 grid, manga storyboard, thin black borders, "
        f"panel 1: {p1}, panel 2: {p2}, panel 3: {p3}, panel 4: {p4}, "
        "clean ink linework, muted earthy colors, no text, no speech bubbles"
    )
    neg = (
        "single image, full screen, borderless, anime screencap, speech bubble, text, "
        "words, letters, numbers, school uniform, modern clothes, 3d render, photorealistic, watermark"
    )
    return prompt, neg


def build_clean_animation_prompt(
    shot: ShotSpec,
    script: EpisodeScript | None,
    bible: ShowBible,
) -> tuple[str, str]:
    """Deterministic borderless 16:9 anime template for video generation."""
    prompt = f"{shot.visual_prompt}, {LOCKED_STYLE}, borderless"
    neg = f"comic, 4 panels, manga, grid, split screen, border, black bars, {LOCKED_NEGATIVE}"
    return prompt, neg
