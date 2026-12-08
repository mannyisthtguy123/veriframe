"""One production job and one GPU request at a time, with explicit review gates."""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
from pathlib import Path
from typing import Callable

from veriframe.backends.comfy import ComfyWorkerPool
from veriframe.recovery import recover_frame, valid_image
from veriframe.config import RunPodConfig
from veriframe.db import StateDB, hash_payload
from veriframe.schema import CriticReport, ShotList, ShowBible
from veriframe.stages.audio import _synthesize_shot_audio, get_wav_duration
from veriframe.stages.critic import (audit_frame, detect_temporal_spike_frames,
    extract_last_frame, report_passes, verify_and_repair_frame)
from veriframe.stages.editor import (assemble_episode, join_segments, mux_single_shot,
    probe_duration, _run_ffmpeg)


def file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def segment_durations(duration: float, limit: float) -> list[float]:
    # Equal segments avoid a tiny final continuation; editorial shot remains intact.
    count = math.ceil(duration / limit)
    return [duration / count] * count


def save_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


async def render_episode(cfg: RunPodConfig, show_dir: Path, episode_id: str,
                         worker_urls: list[str] | None, tts_url: str,
                         mode: str = "frame", progress: Callable[[str], None] = print) -> Path | None:
    if mode not in {"frame", "shot", "scene", "episode"}:
        raise ValueError("Unknown render mode")
    ep = show_dir / episode_id
    bible = ShowBible.model_validate_json((show_dir / "show_bible.json").read_text())
    plan_path = ep / "shot_list.json"
    plan = ShotList.model_validate_json(plan_path.read_text())
    if not plan.shots or len({s.shot_id for s in plan.shots}) != len(plan.shots):
        raise ValueError("Shot list is empty or contains duplicate IDs")
    selected = plan.shots
    if mode in {"frame", "shot"}:
        selected = plan.shots[:1]
    elif mode == "scene":
        selected = [s for s in plan.shots if s.scene_id == plan.shots[0].scene_id]
    db = StateDB(show_dir / "state.db")
    pool = ComfyWorkerPool(cfg, worker_urls=worker_urls)
    dependencies = {str(p): file_digest(p) for p in sorted(Path("workflows").glob("*.json"))}
    for p in sorted(Path(__file__).parent.rglob("*.py")):
        dependencies[str(p)] = file_digest(p)
    for c in bible.characters:
        for name in [*c.reference_images, c.voice_ref_path]:
            if name:
                p = Path(name)
                if not p.is_file():
                    raise ValueError(f"Missing character reference: {p}")
                dependencies[str(p)] = file_digest(p)

    # Measure all selected speech before spending GPU time on frames/video.
    measured = {}
    for shot in selected:
        db.upsert_shot(shot.shot_id, episode_id, shot.scene_id,
                       hash_payload(shot.model_dump()), shot.duration_sec)
        progress(f"Audio: {shot.shot_id} (one at a time)")
        audio_key = hash_payload({"shot": shot.model_dump(), "bible": bible.model_dump(),
                                 "tts": cfg.models.tts, "dependencies": dependencies})
        audio_dir = ep / "audio" / audio_key
        audio = audio_dir / f"{shot.shot_id}.wav"
        ready = audio_dir / "complete.json"
        if ready.exists() and audio.exists() and json.loads(ready.read_text()).get("sha") == file_digest(audio):
            shot.duration_sec = max(shot.duration_sec, get_wav_duration(audio) + (0.35 if shot.dialogue_text else 0))
            if shot.duration_sec > 12:
                raise ValueError(f"{shot.shot_id}: split dialogue longer than 12 seconds")
            db.set_shot_audio(shot.shot_id, str(audio), shot.duration_sec)
        else:
            await _synthesize_shot_audio(asyncio.Semaphore(1), tts_url, cfg.models.tts,
                                         bible, shot, audio_dir, db)
            save_json(ready, {"sha": file_digest(audio)})
        measured[shot.shot_id] = shot.duration_sec
    if mode != "frame":
        total = sum(measured.values())
        save_json(ep / "timing_report.json", {"mode": mode, "seconds": total, "shots": measured})
        if mode == "episode" and not cfg.render.min_episode_seconds <= total <= cfg.render.max_episode_seconds:
            raise ValueError(f"Measured audio/holds total {total:.1f}s; revise pacing to 240-300s before rendering.")
        (ep / "timed_shot_list.json").write_text(plan.model_dump_json(indent=2))

    previous_exit: Path | None = None
    previous_scene: str | None = None
    previous_clip: Path | None = None
    for number, shot in enumerate(selected, 1):
        same_scene = previous_scene == shot.scene_id
        reference = previous_exit if same_scene and shot.continue_previous_shot else None
        # A camera cut must get a fresh composition. Cast images are critic references,
        # never an entire collage fed to img2img as if it were a shot.
        signature = hash_payload({"shot": shot.model_dump(), "cfg": cfg.model_dump(),
            "bible": bible.model_dump(), "dependencies": dependencies,
            "previous": file_digest(previous_clip) if same_scene and previous_clip else None})
        out = ep / "renders" / shot.shot_id / signature
        out.mkdir(parents=True, exist_ok=True)
        marker = out / "complete.json"
        clip = out / "shot.mp4"
        mux = ep / "muxed_shots" / f"{shot.shot_id}_mux.mp4"
        exit_path = out / "exit.png"
        cached = json.loads(marker.read_text()) if marker.exists() else {}
        if (mode != "frame" and clip.exists() and exit_path.exists() and mux.exists()
                and all(file_digest(p) == cached.get(k) for p, k in
                        [(clip, "clip"), (exit_path, "exit"), (mux, "mux")])):
            db.set_shot_video(shot.shot_id, str(clip))
            previous_exit, previous_scene, previous_clip = exit_path, shot.scene_id, clip
            progress(f"Verified cached shot {number}/{len(selected)}: {shot.shot_id}")
            continue

        frame_marker = out / "approved_frame.json"
        approved = json.loads(frame_marker.read_text()) if frame_marker.exists() else {}
        approved_path = Path(approved["path"]) if approved.get("path") else None
        if approved_path and approved_path.is_file() and file_digest(approved_path) == approved.get("sha"):
            best = approved_path
            report = CriticReport.model_validate(approved["report"])
        else:
            db.reset_visuals(shot.shot_id)
            candidates = []
            for attempt in range(cfg.render.keyframe_candidates):
                progress(f"Shot {number}/{len(selected)}: {shot.shot_id}, image candidate {attempt+1}")
                candidate = out / f"candidate_{attempt+1}.png"
                seed = int(signature[:8], 16) + attempt
                if valid_image(candidate):
                    progress(f"Reusing saved candidate: {candidate.name}")
                elif reference:
                    await pool.render_conditioned_keyframe(shot, reference, candidate, denoise=0.48, seed=seed)
                else:
                    await pool.render_keyframe(shot, candidate, seed=seed)
                # No histogram continuity gate across intentional camera cuts.
                report = await audit_frame(cfg, candidate, shot, bible, prev_frame_path=previous_exit if same_scene else None, check_palette=bool(reference))
                save_json(out / f"candidate_{attempt+1}_qc.json", report.model_dump())
                db.promote_frame_if_better(shot.shot_id, str(candidate), report.score)
                candidates.append((candidate, report))
            passing = [(p, r) for p, r in candidates if report_passes(r, cfg.render.pass_score_threshold)]
            if passing:
                best, report = max(passing, key=lambda item: item[1].score)
            else:
                best, report = max(candidates, key=lambda item: item[1].score)
                best, report = await recover_frame(
                    cfg, pool, shot, bible, [p for p, r in candidates],
                    out / "recovery", progress=progress,
                    threshold=cfg.render.pass_score_threshold,
                )
        # Store the actual selected image even if another rejected frame scored higher.
        with db._connect() as conn:
            conn.execute("UPDATE shots SET best_frame_path=?, best_score=? WHERE shot_id=?",
                         (str(best), report.score, shot.shot_id))
        save_json(out / "selected_qc.json", report.model_dump())
        if not report_passes(report, cfg.render.pass_score_threshold):
            db.set_shot_status(shot.shot_id, "needs_review", [d.model_dump() for d in report.defects])
            raise ValueError(f"{shot.shot_id}: image needs review; video was not generated")
        db.set_shot_status(shot.shot_id, "keyframe_approved", [])
        save_json(frame_marker, {"path": str(best), "sha": file_digest(best), "report": report.model_dump()})
        if mode == "frame":
            progress("preview_ready: inspect the first shot image before animating")
            return best

        segments = []
        start = best
        durations = segment_durations(shot.duration_sec, cfg.render.segment_seconds)
        for part, seconds in enumerate(durations, 1):
            progress(f"{shot.shot_id}: animation segment {part}/{len(durations)}")
            segment_shot = shot.model_copy(update={"duration_sec": seconds})
            raw = out / f"segment_{part}_raw.mp4"
            trimmed = out / f"segment_{part}.mp4"
            segment_start = start
            raw_marker = out / f"segment_{part}_render.json"
            raw_state = json.loads(raw_marker.read_text()) if raw_marker.exists() else {}
            start_sha = file_digest(start)
            if not (raw.exists() and raw_state.get("start_sha") == start_sha
                    and raw_state.get("sha") == file_digest(raw)):
                await pool.animate_shot(segment_shot, start, raw)
                save_json(raw_marker, {"start_sha": start_sha, "sha": file_digest(raw)})
            else:
                progress(f"Reusing rendered segment {part}; running QC")
            if await probe_duration(raw) + 0.05 < seconds:
                raise ValueError(f"{shot.shot_id}: animator returned a short clip")
            await _run_ffmpeg(["-i", str(raw), "-t", str(seconds), "-an", "-vf",
                f"fps={cfg.render.fps}", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", str(trimmed)])
            spikes = await asyncio.to_thread(detect_temporal_spike_frames, trimmed)
            save_json(out / f"segment_{part}_motion_qc.json", {"spike_frames": spikes})
            if spikes:
                db.set_shot_status(shot.shot_id, "needs_review")
                raise ValueError(f"{shot.shot_id}: motion spikes at {spikes}; review clip before continuing")
            start = extract_last_frame(trimmed, out / f"segment_{part}_exit.png")
            if start is None:
                raise ValueError(f"Cannot extract final frame from {trimmed}")
            ending = shot.model_copy(update={"visual_prompt":
                f"End of this action: {shot.motion_prompt}. Preserve characters, wardrobe, location and camera of: {shot.visual_prompt}"})
            end_report = await audit_frame(cfg, start, ending, bible, prev_frame_path=segment_start, check_palette=False)
            save_json(out / f"segment_{part}_exit_qc.json", end_report.model_dump())
            if not report_passes(end_report, cfg.render.pass_score_threshold):
                db.set_shot_status(shot.shot_id, "needs_review")
                raise ValueError(f"{shot.shot_id}: animation exit frame failed QC")
            segments.append(trimmed)
        await join_segments(segments, clip)
        exit_path.write_bytes(start.read_bytes())
        audio = Path(db.get_shot(shot.shot_id)["audio_path"])
        await mux_single_shot(cfg, clip, audio, mux, shot.duration_sec)
        db.set_shot_video(shot.shot_id, str(clip))
        save_json(marker, {"clip": file_digest(clip), "exit": file_digest(exit_path), "mux": file_digest(mux)})
        previous_exit, previous_scene, previous_clip = exit_path, shot.scene_id, clip
    if mode == "scene":
        scene_id = selected[0].scene_id
        scene_path = ep / "scene_previews" / f"{scene_id}.mp4"
        scene_path.parent.mkdir(parents=True, exist_ok=True)
        await join_segments([ep / "muxed_shots" / f"{s.shot_id}_mux.mp4" for s in selected], scene_path)
        sound_path = ep / "sound_plans" / f"{scene_id}.json"
        if sound_path.exists():
            from veriframe.sound_plan import SceneSoundPlan, mix_scene
            sound = SceneSoundPlan.model_validate_json(sound_path.read_text())
            if sound.scene_id != scene_id:
                raise ValueError("Sound plan scene ID mismatch")
            scene_path = await mix_scene(scene_path, sound, scene_path.with_name(f"{scene_id}_sound.mp4"))
        progress(f"preview_ready: scene assembled at {scene_path}")
        return scene_path
    if mode != "episode":
        progress("preview_ready: inspect the clips before rendering the whole episode")
        return mux
    progress("Mastering episode")
    result = await assemble_episode(cfg, plan, ep, db)
    progress("completed")
    return result
