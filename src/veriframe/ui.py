from __future__ import annotations

import asyncio
from collections import defaultdict
from pathlib import Path
from typing import Literal
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from ollama import AsyncClient
from pydantic import BaseModel, Field

from veriframe.backends.comfy import ComfyWorkerPool
from veriframe.config import RunPodConfig, load_config
from veriframe.db import StateDB, hash_payload
from veriframe.schema import EpisodeScript, ShotList, ShotSpec, ShowBible, WorkLogEntry
from veriframe.stages.audio import generate_episode_audio
from veriframe.stages.critic import detect_temporal_spike_frames, extract_last_frame, plan_next_shot_continuity, verify_and_repair_frame
from veriframe.stages.director import direct_episode
from veriframe.stages.editor import assemble_episode, mux_single_shot
from veriframe.stages.storyboard_sheet import build_clean_animation_prompt, build_shot_manga_storyboard_prompt
from veriframe.stages.scriptwriter import write_episode_script

Path("workspace/shows").mkdir(parents=True, exist_ok=True)

app = FastAPI(title="VeriFrame Studio")
app.mount("/media", StaticFiles(directory="workspace"), name="media")

_RENDER_TASKS: dict[str, str] = {}


class DirectorChatRequest(BaseModel):
    message: str
    target_shot_ids: list[str] = Field(default_factory=list)


class DirectorRevisionResponse(BaseModel):
    director_reply: str
    updated_shots: list[ShotSpec]


class ShotPatchRequest(BaseModel):
    framing: Literal["wide", "medium", "close_up", "over_shoulder"] | None = None
    render_tier: Literal["workhorse", "hero"] | None = None
    camera_motion: str | None = None
    dialogue_text: str | None = None
    visual_prompt: str | None = None


class RenderLaunchRequest(BaseModel):
    worker_urls: list[str] = Field(default_factory=list)
    tts_url: str = "http://127.0.0.1:8020"


def _to_media_url(local_path: str | None) -> str | None:
    if not local_path:
        return None
    p = Path(local_path)
    try:
        rel = p.resolve().relative_to(Path("workspace").resolve())
        return f"/media/{rel.as_posix()}"
    except ValueError:
        return None


def _get_cfg() -> RunPodConfig:
    return load_config("configs/runpod.yaml")


@app.get("/api/shows")
def list_shows() -> dict[str, list[str]]:
    base = Path("workspace/shows")
    shows = sorted([d.name for d in base.iterdir() if d.is_dir()]) if base.exists() else []
    return {"shows": shows}


@app.get("/api/shows/{show_id}/episodes/{episode_id}/state")
def get_episode_state(show_id: str, episode_id: str) -> dict:
    show_dir = Path("workspace/shows") / show_id
    ep_dir = show_dir / episode_id
    bible_path = show_dir / "show_bible.json"
    if not bible_path.exists():
        raise HTTPException(status_code=404, detail=f"Show '{show_id}' not found.")

    bible = ShowBible.model_validate_json(bible_path.read_text(encoding="utf-8"))
    sample_log_path = show_dir / "sample_work_log.json"
    sample_log = (
        WorkLogEntry.model_validate_json(sample_log_path.read_text(encoding="utf-8")).model_dump()
        if sample_log_path.exists()
        else None
    )

    script_path = ep_dir / "episode_script.json"
    script = (
        EpisodeScript.model_validate_json(script_path.read_text(encoding="utf-8")).model_dump()
        if script_path.exists()
        else None
    )

    shot_list_path = ep_dir / "shot_list.json"
    shot_list = (
        ShotList.model_validate_json(shot_list_path.read_text(encoding="utf-8")).model_dump()
        if shot_list_path.exists()
        else None
    )

    db_rows: dict[str, dict] = {}
    db_path = show_dir / "state.db"
    if db_path.exists():
        db = StateDB(db_path)
        with db._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM shots WHERE episode_id = ? ORDER BY shot_id", (episode_id,)
            ).fetchall()
        for r in rows:
            item = dict(r)
            item["frame_url"] = _to_media_url(item.get("best_frame_path"))
            item["video_url"] = _to_media_url(item.get("video_path"))
            db_rows[item["shot_id"]] = item

    sb_dir = ep_dir / "storyboard_pages"
    sb_pages = [
        _to_media_url(str(p))
        for p in sorted(sb_dir.glob("page_*.png"))
        if _to_media_url(str(p))
    ] if sb_dir.exists() else []
    active_ids: set[str] = set()
    if script and isinstance(script.get("scenes"), list):
        for sc in script["scenes"]:
            for dl in sc.get("dialogue", []) or []:
                if dl.get("speaker_id"):
                    active_ids.add(dl["speaker_id"])
    if shot_list and isinstance(shot_list.get("shots"), list):
        for sh in shot_list["shots"]:
            for cid in sh.get("characters_present", []) or []:
                active_ids.add(cid)
            if sh.get("speaker_id"):
                active_ids.add(sh["speaker_id"])

    ep_chars = []
    for c in bible.characters:
        panel_p = show_dir / "characters" / "panels" / f"{c.character_id}.png"
        lineup_p = show_dir / "characters" / "cast_lineup.png"
        portrait = _to_media_url(str(panel_p)) if panel_p.exists() else (
            _to_media_url(c.reference_images[-1]) if c.reference_images else None
        )
        ep_chars.append({
            "character_id": c.character_id,
            "name": c.name,
            "visual_description": c.visual_description,
            "portrait_url": portrait,
            "lineup_url": _to_media_url(str(lineup_p)) if lineup_p.exists() else None,
            "in_episode": (c.character_id in active_ids) if active_ids else True,
        })

    master_path = ep_dir / f"{episode_id}_master.mp4"
    return {
        "episode_characters": ep_chars,
        "storyboard_pages": sb_pages,
        "bible": bible.model_dump(),
        "sample_log": sample_log,
        "script": script,
        "shot_list": shot_list,
        "db_shots": db_rows,
        "render_status": _RENDER_TASKS.get(f"{show_id}:{episode_id}", "idle"),
        "master_url": _to_media_url(str(master_path)) if master_path.exists() else None,
    }


async def _background_plan(show_id: str, episode_id: str, work_log: WorkLogEntry) -> None:
    key = f"{show_id}:{episode_id}"
    try:
        _RENDER_TASKS[key] = "1/2 Scriptwriter: drafting Episode 1 script..."
        cfg = _get_cfg()
        show_dir = Path("workspace/shows") / show_id
        ep_dir = show_dir / episode_id
        bible = ShowBible.model_validate_json((show_dir / "show_bible.json").read_text(encoding="utf-8"))
        db = StateDB(show_dir / "state.db")

        script = await write_episode_script(cfg, bible, work_log, episode_id, ep_dir)
        _RENDER_TASKS[key] = f"2/2 Director: building shot list for {len(script.scenes)} scenes..."
        await direct_episode(cfg, bible, script, ep_dir, db)
        _RENDER_TASKS[key] = "idle"
    except Exception as exc:
        import traceback
        traceback.print_exc()
        _RENDER_TASKS[key] = f"error: {exc}"


@app.post("/api/shows/{show_id}/episodes/{episode_id}/plan")
async def plan_episode(show_id: str, episode_id: str, work_log: WorkLogEntry) -> dict:
    key = f"{show_id}:{episode_id}"
    if _RENDER_TASKS.get(key, "").startswith(("1/2", "2/2")):
        return {"status": "already_running", "render_status": _RENDER_TASKS[key]}
    _RENDER_TASKS[key] = "1/2 Scriptwriter: drafting Episode 1 script..."
    asyncio.create_task(_background_plan(show_id, episode_id, work_log))
    return {"status": "started", "render_status": _RENDER_TASKS[key]}


@app.post("/api/shows/{show_id}/episodes/{episode_id}/director-chat")
async def director_chat(show_id: str, episode_id: str, req: DirectorChatRequest) -> dict:
    cfg = _get_cfg()
    show_dir = Path("workspace/shows") / show_id
    ep_dir = show_dir / episode_id
    shot_list_path = ep_dir / "shot_list.json"
    if not shot_list_path.exists():
        raise HTTPException(status_code=400, detail="Generate a shot list first.")

    bible = ShowBible.model_validate_json((show_dir / "show_bible.json").read_text(encoding="utf-8"))
    shot_list = ShotList.model_validate_json(shot_list_path.read_text(encoding="utf-8"))
    db = StateDB(show_dir / "state.db")

    subset = (
        [s for s in shot_list.shots if s.shot_id in req.target_shot_ids]
        if req.target_shot_ids
        else shot_list.shots[:12]
    )

    client = AsyncClient(host=cfg.ollama_url)
    prompt = f"""Show Style: {bible.style_prompt}
Director Note from Showrunner: {req.message}

Current Shots Under Review:
{ShotList(episode_id=episode_id, shots=subset).model_dump_json(indent=2)}

Revise ONLY the shots needed to satisfy the showrunner's note while preserving valid shot_id and scene_id values."""

    resp = await client.chat(
        think=False,
        model=cfg.models.director,
        messages=[
            {
                "role": "system",
                "content": "You are an anime episode director collaborating live with the showrunner. Apply requested camera, pacing, dialogue, or render_tier ('workhorse' vs 'hero') edits cleanly.",
            },
            {"role": "user", "content": prompt},
        ],
        format=DirectorRevisionResponse.model_json_schema(),
        options={"temperature": 0.4, "num_ctx": 24576, "num_predict": 12288},
    )
    revision = DirectorRevisionResponse.model_validate_json(resp.message.content)
    updates_by_id = {s.shot_id: s for s in revision.updated_shots}

    for idx, existing in enumerate(shot_list.shots):
        if existing.shot_id in updates_by_id:
            revised = updates_by_id[existing.shot_id]
            shot_list.shots[idx] = revised
            db.upsert_shot(
                shot_id=revised.shot_id,
                episode_id=episode_id,
                scene_id=revised.scene_id,
                prompt_hash=hash_payload(revised.model_dump()),
                duration_sec=revised.duration_sec,
            )

    shot_list_path.write_text(shot_list.model_dump_json(indent=2), encoding="utf-8")
    return {
        "director_reply": revision.director_reply,
        "updated_count": len(updates_by_id),
        "shot_list": shot_list.model_dump(),
    }


@app.post("/api/shows/{show_id}/episodes/{episode_id}/shots/{shot_id}")
def patch_shot(show_id: str, episode_id: str, shot_id: str, patch: ShotPatchRequest) -> dict:
    show_dir = Path("workspace/shows") / show_id
    ep_dir = show_dir / episode_id
    shot_list_path = ep_dir / "shot_list.json"
    shot_list = ShotList.model_validate_json(shot_list_path.read_text(encoding="utf-8"))
    db = StateDB(show_dir / "state.db")

    for shot in shot_list.shots:
        if shot.shot_id == shot_id:
            for field, val in patch.model_dump(exclude_none=True).items():
                setattr(shot, field, val)
            db.upsert_shot(
                shot_id=shot.shot_id,
                episode_id=episode_id,
                scene_id=shot.scene_id,
                prompt_hash=hash_payload(shot.model_dump()),
                duration_sec=shot.duration_sec,
            )
            shot_list_path.write_text(shot_list.model_dump_json(indent=2), encoding="utf-8")
            return {"ok": True, "shot": shot.model_dump()}

    raise HTTPException(status_code=404, detail=f"Shot {shot_id} not found.")


async def _background_render(
    show_id: str, episode_id: str, worker_urls: list[str] | None, tts_url: str
) -> None:
    key = f"{show_id}:{episode_id}"
    try:
        import numpy as np
        from PIL import Image, ImageDraw
        from veriframe.stages.audio import get_wav_duration
        from veriframe.stages.editor import mux_single_shot
        from veriframe.stages.storyboard_sheet import LOCKED_NEGATIVE, LOCKED_STYLE

        cfg = _get_cfg()
        show_dir = Path("workspace/shows") / show_id
        ep_dir = show_dir / episode_id
        bible = ShowBible.model_validate_json((show_dir / "show_bible.json").read_text(encoding="utf-8"))
        shot_list = ShotList.model_validate_json((ep_dir / "shot_list.json").read_text(encoding="utf-8"))
        db = StateDB(show_dir / "state.db")
        total_shots = len(shot_list.shots)

        # Stage 3: Ensure dialogue WAV stems exist
        audio_dir = ep_dir / "audio"
        if all((audio_dir / f"{s.shot_id}.wav").exists() for s in shot_list.shots):
            for s in shot_list.shots:
                wav_p = audio_dir / f"{s.shot_id}.wav"
                s.duration_sec = max(2.0, min(6.0, get_wav_duration(wav_p)))
                db.set_shot_audio(s.shot_id, str(wav_p), s.duration_sec)
            _RENDER_TASKS[key] = f"3/6 Audio stems ready ({total_shots}/{total_shots})"
        else:
            _RENDER_TASKS[key] = "3/6 Generating multi-voice dialogue stems..."
            shot_list = await generate_episode_audio(cfg, bible, shot_list, ep_dir, db, tts_url=tts_url)

        pool = ComfyWorkerPool(cfg, worker_urls=worker_urls)
        sb_dir = ep_dir / "storyboard_pages"
        kf_dir = ep_dir / "keyframes"
        clip_dir = ep_dir / "clips"
        mux_dir = ep_dir / "muxed_shots"
        sb_dir.mkdir(parents=True, exist_ok=True)
        kf_dir.mkdir(parents=True, exist_ok=True)

        scenes_grouped: dict[str, list[ShotSpec]] = defaultdict(list)
        for s in shot_list.shots:
            scenes_grouped[s.scene_id].append(s)

        total_scenes = len(scenes_grouped)
        shots_completed = 0

        def _is_valid_frame(img_path: Path) -> bool:
            if not (img_path.exists() and img_path.stat().st_size > 15000):
                return False
            with Image.open(img_path) as im:
                arr = np.asarray(im.convert("RGB"), dtype=np.float32)
                return float(arr.std()) > 18.0 and 15.0 < float(arr.mean()) < 240.0

        def _compose_2x2_manga(frame_paths: list[Path], out_path: Path) -> None:
            pw, ph, gap, border = 620, 350, 14, 16
            canvas = Image.new("RGB", (border * 2 + pw * 2 + gap, border * 2 + ph * 2 + gap), (18, 20, 24))
            draw = ImageDraw.Draw(canvas)
            coords = [
                (border, border),
                (border + pw + gap, border),
                (border, border + ph + gap),
                (border + pw + gap, border + ph + gap),
            ]
            for i, (x, y) in enumerate(coords):
                fp = frame_paths[i % len(frame_paths)]
                with Image.open(fp) as im:
                    panel = im.convert("RGB").resize((pw, ph), Image.Resampling.LANCZOS)
                canvas.paste(panel, (x, y))
                draw.rectangle([x - 2, y - 2, x + pw + 1, y + ph + 1], outline=(235, 238, 245), width=3)
            canvas.save(out_path, format="PNG")

        # Sequential Scene-by-Scene Production (1 scene at a time)
        for sc_idx, (sc_id, sc_shots) in enumerate(scenes_grouped.items(), start=1):
            _RENDER_TASKS[key] = f"Scene {sc_idx}/{total_scenes} ({sc_id}): rendering high-res anime frames..."

            async def _render_clean_frame(idx_in_scene: int, shot: ShotSpec) -> Path:
                clean_kf = kf_dir / f"{shot.shot_id}_clean.png"
                if not _is_valid_frame(clean_kf):
                    hq_prompt = f"masterpiece, best quality, {shot.visual_prompt}, {LOCKED_STYLE}, borderless"
                    hq_neg = f"comic, 4 panels, manga grid, split screen, border, sketch, monochrome, blank, {LOCKED_NEGATIVE}"
                    hq_shot = shot.model_copy(update={"visual_prompt": hq_prompt, "negative_prompt": hq_neg})
                    for attempt in range(3):
                        await pool.render_keyframe(hq_shot, clean_kf, seed=9100 + sc_idx * 100 + idx_in_scene * 10 + attempt)
                        if _is_valid_frame(clean_kf):
                            break
                if not _is_valid_frame(clean_kf):
                    raise RuntimeError(
                        f"{shot.shot_id}: image failed basic validation after retries; "
                        "stopping before video generation."
                    )
                return clean_kf

            clean_frames = []
            for i, s in enumerate(sc_shots):
                _RENDER_TASKS[key] = f"Scene {sc_idx}/{total_scenes} ({sc_id}): frame {i+1}/{len(sc_shots)}..."
                clean_frames.append(await _render_clean_frame(i, s))

            # Assemble true 4-panel manga storyboard sheet from the 4 real scene frames
            for i, shot in enumerate(sc_shots):
                ordered_4 = [clean_frames[(i + k) % len(clean_frames)] for k in range(4)]
                manga_path = sb_dir / f"{shot.shot_id}_manga.png"
                _compose_2x2_manga(ordered_4, manga_path)
                # Display the actual single-frame input used for animation.
                # No critic score has been calculated here.
                import sqlite3
                with sqlite3.connect(str(show_dir / "state.db")) as frame_db:
                    frame_db.execute(
                        "UPDATE shots SET best_frame_path=?, best_score=0.0 "
                        "WHERE episode_id=? AND shot_id=?",
                        (str(clean_frames[i]), episode_id, shot.shot_id),
                    )
                db.set_shot_status(shot.shot_id, "voiced", unresolved_defects=[])

            _RENDER_TASKS[key] = f"Scene {sc_idx}/{total_scenes} ({sc_id}): animating borderless 16:9 clips + audio..."

            async def _animate_and_mux(shot: ShotSpec, clean_kf: Path) -> None:
                nonlocal shots_completed
                raw_clip = clip_dir / f"{shot.shot_id}.mp4"
                mux_clip = mux_dir / f"{shot.shot_id}_mux.mp4"
                audio_path = audio_dir / f"{shot.shot_id}.wav"

                if not (mux_clip.exists() and mux_clip.stat().st_size > 10000):
                    hq_prompt = f"masterpiece, best quality, {shot.visual_prompt}, {LOCKED_STYLE}, borderless"
                    hq_neg = f"comic, 4 panels, manga grid, split screen, border, {LOCKED_NEGATIVE}"
                    anim_shot = shot.model_copy(update={"visual_prompt": hq_prompt, "negative_prompt": hq_neg})
                    if not (raw_clip.exists() and raw_clip.stat().st_size > 10000):
                        await pool.animate_shot(anim_shot, clean_kf, raw_clip)
                        detect_temporal_spike_frames(raw_clip)
                    await mux_single_shot(cfg, raw_clip, audio_path, mux_clip)

                db.set_shot_video(shot.shot_id, str(mux_clip))
                shots_completed += 1
                _RENDER_TASKS[key] = f"Scene {sc_idx}/{total_scenes} ({sc_id}): {shots_completed}/{total_shots} clips done..."

            for i, (s, kf) in enumerate(zip(sc_shots, clean_frames), start=1):
                _RENDER_TASKS[key] = f"Scene {sc_idx}/{total_scenes} ({sc_id}): animating clip {i}/{len(sc_shots)}..."
                await _animate_and_mux(s, kf)

        _RENDER_TASKS[key] = "6/6 Mastering final episode (-14 LUFS)..."
        await assemble_episode(cfg, shot_list, ep_dir, db)
        _RENDER_TASKS[key] = "completed"
    except Exception as exc:
        import traceback
        traceback.print_exc()
        _RENDER_TASKS[key] = f"error: {exc}"


@app.post("/api/shows/{show_id}/episodes/{episode_id}/render")
async def start_render(show_id: str, episode_id: str, req: RenderLaunchRequest) -> dict:
    key = f"{show_id}:{episode_id}"
    workers = [u.strip() for u in req.worker_urls if u.strip()] or None
    asyncio.create_task(_background_render(show_id, episode_id, workers, req.tts_url))
    _RENDER_TASKS[key] = "starting"
    return {"status": "started"}


HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>VeriFrame Studio</title>
<style>
  body { font-family: system-ui, sans-serif; background: #0d1117; color: #e6edf3; margin: 0; }
  header { background: #161b22; padding: 14px 24px; border-bottom: 1px solid #30363d; display: flex; gap: 12px; align-items: center; }
  h1 { font-size: 18px; margin: 0; color: #58a6ff; }
  input, textarea, select, button { background: #0d1117; color: #e6edf3; border: 1px solid #30363d; border-radius: 6px; padding: 8px 10px; font-size: 13px; }
  button { background: #238636; border-color: #2ea043; font-weight: 600; cursor: pointer; }
  button.secondary { background: #21262d; border-color: #30363d; }
  main { display: grid; grid-template-columns: 380px 1fr; gap: 16px; padding: 16px 24px; }
  .panel { background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 14px; margin-bottom: 16px; }
  .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(310px, 1fr)); gap: 12px; }
  .card { background: #0d1117; border: 1px solid #30363d; border-radius: 8px; padding: 10px; }
  .badge { display: inline-block; padding: 2px 7px; border-radius: 12px; font-size: 11px; background: #1f6feb; }
  .badge.hero { background: #a371f7; }
  img, video { width: 100%; border-radius: 6px; margin-top: 8px; background: #010409; }
  textarea { width: 100%; box-sizing: border-box; font-family: monospace; }
</style>
</head>
<body>
<header>
  <h1>VeriFrame Studio</h1>
  <select id="showSelect" onchange="loadState()"></select>
  <input id="epInput" value="ep01" style="width:80px" />
  <button class="secondary" onclick="loadState()">Refresh</button>
  <span id="statusBanner" style="margin-left:auto;color:#7ee787;font-size:13px;">Ready</span>
</header>
<main>
  <div>
    <div class="panel">
      <h3 style="margin-top:0">1. Work Log → Script & Shot List</h3>
      <textarea id="logJson" rows="10" placeholder="Paste WorkLogEntry JSON..."></textarea>
      <button style="margin-top:8px;width:100%" onclick="generatePlan()">Generate Script & Director Shots</button>
    </div>
    <div class="panel">
      <h3 style="margin-top:0">2. Collaborate with Director</h3>
      <textarea id="dirNote" rows="4" placeholder="e.g. Make sc01_sh02 a tight close-up and upgrade it to hero tier..."></textarea>
      <button style="margin-top:8px;width:100%" onclick="sendDirectorNote()">Send Note to Director</button>
      <p id="dirReply" style="font-size:12px;color:#8b949e;margin-bottom:0"></p>
    </div>
    <div class="panel">
      <h3 style="margin-top:0">3. RunPod Parallel Render</h3>
      <input id="workersInput" style="width:100%;box-sizing:border-box" placeholder="ComfyUI URLs (comma-separated, blank = localhost:8188)" />
      <button style="margin-top:8px;width:100%" onclick="launchRender()">Approve Storyboard & Render Episode</button>
      <div id="masterBox"></div>
    </div>
  </div>
  <div>
    <div class="panel">
      <h3 style="margin-top:0">Episode Cast &amp; Character Sheets (<span id="castCount">0</span> characters)</h3>
      <div id="castLineupBox" style="margin-bottom:10px"></div>
      <div id="castGrid" class="grid" style="margin-bottom:16px"></div>
      <h3 style="margin-top:0">Anime Production Storyboard Sheets (6-Panel Sequence Pages)</h3>
      <div id="sbPagesGrid" class="grid" style="margin-bottom:16px"></div>
      <h3 style="margin-top:0">Episode Script</h3>
      <pre id="scriptBox" style="white-space:pre-wrap;font-size:12px;color:#c9d1d9;max-height:260px;overflow-y:auto;background:#0d1117;padding:10px;border-radius:6px;border:1px solid #30363d;margin-bottom:16px">Loading script...</pre>
      <h3 style="margin-top:0">Storyboard, Critic QC & Live Clips (<span id="shotCount">0</span> shots)</h3>
      <div id="shotGrid" class="grid"></div>
    </div>
  </div>
</main>
<script>
async function init() {
  const res = await fetch('/api/shows');
  const data = await res.json();
  const sel = document.getElementById('showSelect');
  sel.innerHTML = data.shows.map(s => `<option value="${s}">${s}</option>`).join('');
  if (data.shows.length) loadState();
}
async function loadState() {
  if (Array.from(document.querySelectorAll('video')).some(v => !v.paused && !v.ended && v.readyState > 2)) return;
  if (window._masterMounted && window._lastStatus === 'completed') return;
  const show = document.getElementById('showSelect').value;
  const ep = document.getElementById('epInput').value;
  if (!show) return;
  const res = await fetch(`/api/shows/${show}/episodes/${ep}/state`);
  if (!res.ok) return;
  const data = await res.json();
  if (data.sample_log && !document.getElementById('logJson').value) {
    document.getElementById('logJson').value = JSON.stringify(data.sample_log, null, 2);
  }
  document.getElementById('statusBanner').textContent = 'Pipeline: ' + data.render_status;
  if (data.episode_characters) {
    const chars = data.episode_characters;
    document.getElementById('castCount').textContent = chars.length;
    const lineupUrl = chars.find(c => c.lineup_url)?.lineup_url;
    document.getElementById('castLineupBox').innerHTML = lineupUrl
      ? `<details><summary style="cursor:pointer;font-size:12px;color:#58a6ff">View Full Cast Lineup Sheet</summary><img src="${lineupUrl}?t=${Date.now()}" style="max-height:240px;object-fit:contain" /></details>`
      : '';
    document.getElementById('castGrid').innerHTML = chars.map(c => `
      <div class="card">
        <div style="display:flex;justify-content:space-between;align-items:center">
          <strong>${c.name}</strong>
          <span class="badge" style="background:${c.in_episode ? '#238636' : '#30363d'}">${c.in_episode ? 'IN EPISODE' : 'CAST'} · ${c.character_id}</span>
        </div>
        ${c.portrait_url ? `<img src="${c.portrait_url}?t=${Date.now()}" style="max-height:210px;object-fit:cover" />` : ''}
        <p style="font-size:11px;color:#8b949e;margin:6px 0 0">${c.visual_description}</p>
      </div>
    `).join('');
  }
  if (data.script) document.getElementById('scriptBox').textContent = JSON.stringify(data.script, null, 2);
  if (data.storyboard_pages && data.storyboard_pages.length) {
    document.getElementById('sbPagesGrid').innerHTML = data.storyboard_pages.map((u, i) =>
      `<div class="card"><strong>${u.split('/').pop().replace('.png','').toUpperCase()}</strong><img src="${u}?t=${Date.now()}" /></div>`
    ).join('');
  }
  if (data.master_url) {
  window._lastStatus = data.render_status;
    document.getElementById('masterBox').innerHTML = `<p style="color:#7ee787;font-size:12px">Master Ready:</p><video controls src="${data.master_url}"></video><div style="margin-top:6px"><a href="${data.master_url}" target="_blank" download="ep01_master.mp4" style="color:#58a6ff;font-size:13px;font-weight:600">Open / Download Master MP4</a></div>`;
  }
  if (data.master_url) window._masterMounted = true;
  const shots = data.shot_list ? data.shot_list.shots : [];
  document.getElementById('shotCount').textContent = shots.length;
  const db = data.db_shots || {};
  document.getElementById('shotGrid').innerHTML = shots.map(s => {
    const st = db[s.shot_id] || {};
    const media = st.video_url
      ? `<video controls src="${st.video_url}"></video>`
      : (st.frame_url ? `<img src="${st.frame_url}" />` : '');
    return `<div class="card">
      <div style="display:flex;justify-content:space-between;align-items:center">
        <strong>${s.shot_id}</strong>
        <span class="badge ${s.render_tier}">${s.render_tier} · ${s.framing} · ${s.duration_sec}s</span>
      </div>
      <div style="font-size:11px;color:#8b949e;margin-top:4px">Status: ${st.status || 'planned'} | QC: ${(st.best_score || 0).toFixed(2)}</div>
      <p style="font-size:12px;margin:6px 0"><em>${s.dialogue_text || '[Action / Reaction Cut]'}</em></p>
      <p style="font-size:11px;color:#8b949e;margin:0">${s.visual_prompt}</p>
      ${media}
    </div>`;
  }).join('');
}
async function generatePlan() {
  const show = document.getElementById('showSelect').value;
  const ep = document.getElementById('epInput').value;
  document.getElementById('statusBanner').textContent = 'Scriptwriter & Director running...';
  await fetch(`/api/shows/${show}/episodes/${ep}/plan`, {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: document.getElementById('logJson').value
  });
  loadState();
}
async function sendDirectorNote() {
  const show = document.getElementById('showSelect').value;
  const ep = document.getElementById('epInput').value;
  const res = await fetch(`/api/shows/${show}/episodes/${ep}/director-chat`, {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({message: document.getElementById('dirNote').value})
  });
  const data = await res.json();
  document.getElementById('dirReply').textContent = data.director_reply || '';
  loadState();
}
async function launchRender() {
  const show = document.getElementById('showSelect').value;
  const ep = document.getElementById('epInput').value;
  const workers = document.getElementById('workersInput').value.split(',');
  await fetch(`/api/shows/${show}/episodes/${ep}/render`, {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({worker_urls: workers})
  });
  loadState();
}
setInterval(loadState, 4000);
init();
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return HTML_PAGE