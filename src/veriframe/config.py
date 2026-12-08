from __future__ import annotations

from pathlib import Path
import yaml
from pydantic import BaseModel, Field


class ModelConfig(BaseModel):
    scriptwriter: str
    director: str
    critic_vlm: str
    tts: str
    image_gen: str
    video_workhorse: str
    video_hero: str


class RenderConfig(BaseModel):
    width: int
    height: int
    fps: int
    max_attempts_per_defect: int = 2
    pass_score_threshold: float = 0.85
    min_episode_seconds: float = 240.0
    max_episode_seconds: float = 300.0
    keyframe_candidates: int = Field(default=2, ge=1, le=4)
    segment_seconds: float = Field(default=6.0, ge=2.0, le=6.0)
    release_comfy_memory: bool = True


class RunPodConfig(BaseModel):
    ollama_url: str
    comfy_url: str
    max_parallel_workers: int = 8
    models: ModelConfig
    render: RenderConfig


def load_config(config_path: str | Path = "configs/runpod.yaml") -> RunPodConfig:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return RunPodConfig.model_validate(data)
