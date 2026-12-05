from __future__ import annotations

from pathlib import Path
import yaml
from pydantic import BaseModel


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