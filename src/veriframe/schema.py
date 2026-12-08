from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field

class WorkLogEntry(BaseModel):
    log_id: str
    session_date: str
    project_name: str
    goal: str
    what_happened: list[str] = Field(
        description="Chronological bullet points of what you and the AI built, broke, or solved"
    )
    funny_or_chaotic_moments: list[str] = Field(default_factory=list)
    raw_notes_or_excerpts: str = ""
    target_runtime_minutes: float = Field(default=4.5, ge=4.0, le=5.0)
    episode_tone: str = "dry anime comedy, fast-paced, sharp banter"

class CharacterRef(BaseModel):
    character_id: str
    name: str
    visual_description: str
    lora_name: str | None = None
    voice_ref_path: str | None = None
    reference_images: list[str] = Field(default_factory=list)


class ShowBible(BaseModel):
    show_id: str
    title: str
    style_prompt: str
    negative_prompt: str
    characters: list[CharacterRef]


class DialogueLine(BaseModel):
    speaker_id: str
    text: str
    delivery_cue: str = "neutral"


class SceneBeat(BaseModel):
    scene_id: str
    location: str
    lighting: str
    summary: str
    target_duration_sec: float = Field(default=45.0, ge=5.0, le=120.0)
    dialogue: list[DialogueLine] = Field(default_factory=list)


class EpisodeScript(BaseModel):
    episode_id: str
    title: str
    hook_summary: str
    scenes: list[SceneBeat]


class ShotSpec(BaseModel):
    shot_id: str
    scene_id: str
    duration_sec: float = Field(ge=1.5, le=12.0)
    render_tier: Literal["workhorse", "hero"] = Field(
        default="workhorse",
        description="Use 'workhorse' (LTX-2.5) for dialogue/reactions, 'hero' (Wan 2.2) for heavy action/establishing cuts",
    )
    camera_motion: str = Field(description="e.g. static shot, slow dolly in, pan left")
    framing: Literal["wide", "medium", "close_up", "over_shoulder"]
    characters_present: list[str] = Field(default_factory=list)
    speaker_id: str | None = None
    dialogue_text: str | None = None
    visual_prompt: str
    negative_prompt: str = ""
    continue_previous_shot: bool = False
    motion_prompt: str = "subtle natural movement, stable camera"


class ShotList(BaseModel):
    episode_id: str
    shots: list[ShotSpec]


class CriticDefect(BaseModel):
    defect_id: str = Field(description="Stable slug, e.g. left_hand_fingers or jacket_color")
    defect_type: Literal["anatomy", "identity", "continuity", "artifact", "composition"]
    scope: Literal["local", "global"]
    severity: Literal["minor", "moderate", "critical"]
    bbox_2d: list[int] = Field(
        min_length=4,
        max_length=4,
        description="[x1, y1, x2, y2] pixel coordinates on the evaluated frame",
    )
    description: str
    repair_prompt: str


class CriticReport(BaseModel):
    passed: bool
    score: float = Field(ge=0.0, le=1.0)
    defects: list[CriticDefect] = Field(default_factory=list)
