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
from veriframe.stages.critic import detect_temporal_spike_frames, verify_and_repair_frame
from veriframe.stages.director import direct_episode
from veriframe.stages.editor import assemble_episode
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

    master_path = ep_dir / f"{episode_id}_master.mp4"
    return {
        "bible": bible.model_dump(),
        "sample_log": sample_log,
        "script": script,
        "shot_list": shot_list,
        "db_shots": db_rows,
        "render_status": _RENDER_TASKS.get(f"{show_id}:{episode_id}", "idle"),
        "master_url": _to_media_url(str(master_path)) if master_path.exists() else None,
    }


@app.post("/api/shows/{show_id}/episodes/{episode_id}/plan")
async def plan_episode(show_id: str, episode_id: str, work_log: WorkLogEntry) -> dict:
    cfg = _get_cfg()
    show_dir = Path("workspace/shows") / show_id
    ep_dir = show_dir / episode_id
    bible = ShowBible.model_validate_json((show_dir / "show_bible.json").read_text(encoding="utf-8"))
    db = StateDB(show_dir / "state.db")

    script = await write_episode_script(cfg, bible, work_log, episode_id, ep_dir)
    shot_list = await direct_episode(cfg, bible, script, ep_dir, db)
    return {"script": script.model_dump(), "shot_list": shot_list.model_dump()}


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
        cfg = _get_cfg()
        show_dir = Path("workspace/shows") / show_id
        ep_dir = show_dir / episode_id
        bible = ShowBible.model_validate_json((show_dir / "show_bible.json").read_text(encoding="utf-8"))
        shot_list = ShotList.model_validate_json((ep_dir / "shot_list.json").read_text(encoding="utf-8"))
        db = StateDB(show_dir / "state.db")
        total_shots = len(shot_list.shots)

        audio_dir = ep_dir / "audio"
        if all((audio_dir / f"{s.shot_id}.wav").exists() for s in shot_list.shots):
            _RENDER_TASKS[key] = f"3/6 Verified {total_shots}/{total_shots} cached audio stems..."
        else:
            _RENDER_TASKS[key] = "3/6 Generating Qwen3-TTS audio stems..."
            shot_list = await generate_episode_audio(cfg, bible, shot_list, ep_dir, db, tts_url=tts_url)

        pool = ComfyWorkerPool(cfg, worker_urls=worker_urls)
        scenes_grouped: dict[str, list[ShotSpec]] = defaultdict(list)
        for s in shot_list.shots:
            scenes_grouped[s.scene_id].append(s)

        kf_done = 0
        _RENDER_TASKS[key] = f"4/6 Keyframes & Critic QC: 0/{total_shots} shots..."
        sem = asyncio.Semaphore(min(cfg.max_parallel_workers, max(1, len(pool.urls))))
        kf_dir = ep_dir / "keyframes"
        repair_dir = ep_dir / "repairs"

        async def _run_scene(shots: list[ShotSpec]) -> None:
            nonlocal kf_done
            async with sem:
                prev_frame: Path | None = None

                async def _inpaint_cb(
                    img_path: Path, mask_path: Path, prompt: str, denoise: float, attempt: int
                ) -> Path:
                    return await pool.inpaint_region(
                        img_path, mask_path, prompt, denoise, attempt, output_dir=repair_dir
                    )

                for shot in shots:
                    rec = db.get_shot(shot.shot_id) or {}
                    existing_kf = rec.get("best_frame_path")
                    if existing_kf and Path(existing_kf).exists():
                        prev_frame = Path(existing_kf)
                        kf_done += 1
                        _RENDER_TASKS[key] = f"4/6 Keyframes & Critic QC: {kf_done}/{total_shots} shots..."
                        continue

                    repairs = sorted(repair_dir.glob(f"{shot.shot_id}_raw_repair*.png"), reverse=True)
                    raw_kf = kf_dir / f"{shot.shot_id}_raw.png"
                    disk_kf = repairs[0] if repairs else (raw_kf if raw_kf.exists() else None)
                    if disk_kf is not None:
                        with db._connect() as conn:
                            conn.execute(
                                "UPDATE shots SET best_frame_path = ?, status = 'keyframe_approved' WHERE shot_id = ?",
                                (str(disk_kf), shot.shot_id),
                            )
                        prev_frame = disk_kf
                        kf_done += 1
                        _RENDER_TASKS[key] = f"4/6 Keyframes & Critic QC: {kf_done}/{total_shots} shots..."
                        continue

                    await pool.render_keyframe(shot, raw_kf)
                    best_frame, _ = await verify_and_repair_frame(
                        cfg, db, shot, bible, raw_kf, repair_dir, _inpaint_cb, prev_frame_path=prev_frame
                    )
                    prev_frame = best_frame
                    kf_done += 1
                    _RENDER_TASKS[key] = f"4/6 Keyframes & Critic QC: {kf_done}/{total_shots} shots..."

        await asyncio.gather(*[_run_scene(shots) for shots in scenes_grouped.values()])

        clip_dir = ep_dir / "clips"
        anim_done = 0
        _RENDER_TASKS[key] = f"5/6 Animating clips: 0/{total_shots} shots..."

        async def _anim(shot: ShotSpec) -> None:
            nonlocal anim_done
            clip_out = clip_dir / f"{shot.shot_id}.mp4"
            if clip_out.exists() and clip_out.stat().st_size > 10000:
                db.set_shot_video(shot.shot_id, str(clip_out))
                anim_done += 1
                _RENDER_TASKS[key] = f"5/6 Animating clips: {anim_done}/{total_shots} shots..."
                return

            rec = db.get_shot(shot.shot_id)
            if not rec or not rec.get("best_frame_path"):
                return
            await pool.animate_shot(shot, rec["best_frame_path"], clip_out)
            detect_temporal_spike_frames(clip_out)
            db.set_shot_video(shot.shot_id, str(clip_out))
            anim_done += 1
            _RENDER_TASKS[key] = f"5/6 Animating clips: {anim_done}/{total_shots} shots..."

        await asyncio.gather(*[_anim(s) for s in shot_list.shots])

        _RENDER_TASKS[key] = "6/6 Mastering final episode (-14 LUFS)..."
        await assemble_episode(cfg, shot_list, ep_dir, db)
        _RENDER_TASKS[key] = "completed"
    except Exception as exc:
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
  if (data.script) document.getElementById('scriptBox').textContent = JSON.stringify(data.script, null, 2);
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