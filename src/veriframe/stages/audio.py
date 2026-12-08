from __future__ import annotations

import asyncio
import wave
from pathlib import Path
import httpx

from veriframe.config import RunPodConfig
from veriframe.db import StateDB
from veriframe.schema import ShotList, ShotSpec, ShowBible


def _write_silent_wav(path: Path, duration_sec: float, sample_rate: int = 24000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    num_frames = int(round(duration_sec * sample_rate))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # 16-bit PCM
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * num_frames)
    return path


def get_wav_duration(path: str | Path) -> float:
    with wave.open(str(path), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
        return round(frames / float(rate), 2)


async def _synthesize_shot_audio(
    sem: asyncio.Semaphore,
    tts_url: str,
    model_name: str,
    bible: ShowBible,
    shot: ShotSpec,
    audio_dir: Path,
    db: StateDB,
) -> None:
    async with sem:
        out_path = audio_dir / f"{shot.shot_id}.wav"

        # Non-speaking shots get clean silent track matching planned duration
        if not shot.dialogue_text or not shot.speaker_id:
            _write_silent_wav(out_path, shot.duration_sec)
            db.set_shot_audio(shot.shot_id, str(out_path), shot.duration_sec)
            return

        char_map = {c.character_id: c for c in bible.characters}
        speaker = char_map.get(shot.speaker_id)
        voice_ref = speaker.voice_ref_path if speaker else None

        payload = {
            "model": model_name,
            "input": shot.dialogue_text,
            "voice": shot.speaker_id,
            "instruct": {
                "caleb": (
                    "Speak in English with a soft, youthful masculine delivery. "
                    "Cold and exhausted, speaking quietly. Natural and understated, "
                    "not an announcer. Keep words clear without exaggerated "
                    "whispering or crying. Respect sentence pauses."
                ),
                "mara": (
                    "Speak in English, warm but practical and alert. "
                    "Natural conversational delivery, protective without melodrama."
                ),
                "silas": (
                    "Speak in English with measured, restrained delivery. "
                    "An experienced innkeeper negotiating carefully under pressure."
                ),
                "vance": (
                    "Speak in English with calm authority and restrained menace. "
                    "Deliberate and conversational, without shouting or theatrical growling."
                ),
            }.get(shot.speaker_id, "Natural, clear conversational delivery."),
            "reference_audio": voice_ref,
            "response_format": "wav",
        }

        async with httpx.AsyncClient(timeout=600.0) as client:
            resp = await client.post(f"{tts_url.rstrip('/')}/v1/audio/speech", json=payload)
            resp.raise_for_status()
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(resp.content)

        # Preserve speech and the planned hold. Never silently truncate a line.
        final_dur = max(shot.duration_sec, get_wav_duration(out_path) + 0.35)
        if final_dur > 12.0:
            raise ValueError(f"{shot.shot_id}: dialogue needs {final_dur:.2f}s; split at a phrase boundary in the director.")
        shot.duration_sec = final_dur
        db.set_shot_audio(shot.shot_id, str(out_path), final_dur)


async def generate_episode_audio(
    cfg: RunPodConfig,
    bible: ShowBible,
    shot_list: ShotList,
    output_dir: str | Path,
    db: StateDB,
    tts_url: str = "http://127.0.0.1:8020",
) -> ShotList:
    audio_dir = Path(output_dir) / "audio"
    sem = asyncio.Semaphore(cfg.max_parallel_workers)

    for shot in shot_list.shots:
        await _synthesize_shot_audio(
            sem, tts_url, cfg.models.tts, bible, shot, audio_dir, db
        )

    # Persist updated shot durations back to shot_list.json
    shot_list_path = Path(output_dir) / "shot_list.json"
    shot_list_path.write_text(shot_list.model_dump_json(indent=2), encoding="utf-8")
    return shot_list
