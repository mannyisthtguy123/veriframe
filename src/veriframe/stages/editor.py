from __future__ import annotations

import asyncio
import shutil
from pathlib import Path

from veriframe.config import RunPodConfig
from veriframe.db import StateDB
from veriframe.schema import ShotList


async def _run_ffmpeg(args: list[str]) -> None:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is not installed or not on PATH.")

    proc = await asyncio.create_subprocess_exec(
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        *args,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        _, stderr = await proc.communicate()
    except asyncio.CancelledError:
        if proc.returncode is None:
            proc.terminate()
        await proc.communicate()
        raise
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg failed: {stderr.decode('utf-8', errors='replace')}")


async def mux_single_shot(
    cfg: RunPodConfig,
    video_in: str | Path,
    audio_in: str | Path,
    mux_out: str | Path,
    duration_sec: float | None = None,
) -> Path:
    """Mux a single animated clip with its WAV dialogue/room-tone stem immediately."""
    v_path = Path(video_in)
    a_path = Path(audio_in)
    out_path = Path(mux_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    from veriframe.stages.audio import get_wav_duration
    spoken = get_wav_duration(a_path)
    duration = duration_sec if duration_sec is not None else spoken + 0.35
    if duration + 0.01 < spoken:
        raise ValueError("Refusing to truncate dialogue during muxing")
    if await probe_duration(v_path) + 0.10 < duration:
        raise ValueError(f"Video is shorter than the required {duration:.2f}s")
    await _run_ffmpeg(
        [
            "-i",
            str(v_path),
            "-i",
            str(a_path),
            "-vf",
            f"scale={cfg.render.width}:{cfg.render.height}:force_original_aspect_ratio=decrease,"
            f"pad={cfg.render.width}:{cfg.render.height}:(ow-iw)/2:(oh-ih)/2,fps={cfg.render.fps}",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-af", "apad",
            "-t", str(duration),
            str(out_path),
        ]
    )
    return out_path


async def assemble_episode(
    cfg: RunPodConfig,
    shot_list: ShotList,
    output_dir: str | Path,
    db: StateDB,
) -> Path:
    out_root = Path(output_dir)
    mux_dir = out_root / "muxed_shots"
    mux_dir.mkdir(parents=True, exist_ok=True)

    muxed_paths: list[Path] = []
    for shot in shot_list.shots:
        record = db.get_shot(shot.shot_id)
        if not record or not record.get("video_path") or not record.get("audio_path"):
            raise FileNotFoundError(
                f"Shot {shot.shot_id} missing rendered video_path or audio_path in StateDB."
            )

        mux_out = mux_dir / f"{shot.shot_id}_mux.mp4"
        if not (mux_out.exists() and mux_out.stat().st_size > 10000):
            await mux_single_shot(cfg, record["video_path"], record["audio_path"], mux_out, shot.duration_sec)
        muxed_paths.append(mux_out.resolve())

    concat_list = out_root / "concat_list.txt"
    concat_list.write_text(
        "\n".join(f"file '{p.as_posix()}'" for p in muxed_paths) + "\n", encoding="utf-8"
    )

    raw_stitch = out_root / "episode_raw.mp4"
    await _run_ffmpeg(
        ["-f", "concat", "-safe", "0", "-i", str(concat_list), "-c", "copy", str(raw_stitch)]
    )

    master_out = out_root / f"{shot_list.episode_id}_master.mp4"
    await _run_ffmpeg(
        [
            "-i",
            str(raw_stitch),
            "-c:v",
            "copy",
            "-af",
            "loudnorm=I=-14:TP=-1.5:LRA=11",
            "-c:a",
            "aac",
            "-b:a",
            "256k",
            str(master_out),
        ]
    )
    duration = await probe_duration(master_out)
    if not cfg.render.min_episode_seconds - 0.25 <= duration <= cfg.render.max_episode_seconds + 0.25:
        raise ValueError(f"Master duration {duration:.2f}s is outside the configured runtime range")
    return master_out


async def probe_duration(path: str | Path) -> float:
    import json
    proc = await asyncio.create_subprocess_exec(
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "json", str(path), stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE)
    try:
        stdout, stderr = await proc.communicate()
    except asyncio.CancelledError:
        if proc.returncode is None:
            proc.terminate()
        await proc.communicate()
        raise
    if proc.returncode:
        raise RuntimeError(f"Unreadable video {path}: {stderr.decode()}")
    return float(json.loads(stdout)["format"]["duration"])


async def join_segments(paths: list[Path], output: Path) -> Path:
    listing = output.with_suffix(".concat.txt")
    listing.write_text("\n".join("file '" + str(p.resolve()).replace("'", "'\\''") + "'" for p in paths) + "\n")
    await _run_ffmpeg(["-f", "concat", "-safe", "0", "-i", str(listing),
                       "-c", "copy", str(output)])
    return output
