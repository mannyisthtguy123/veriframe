from __future__ import annotations

import asyncio
from collections import defaultdict
from pathlib import Path
import typer
from rich.console import Console
from rich.table import Table

from veriframe.backends.comfy import ComfyWorkerPool
from veriframe.config import RunPodConfig, load_config
from veriframe.db import StateDB
from veriframe.schema import (
    CharacterRef,
    EpisodeScript,
    ShotList,
    ShotSpec,
    ShowBible,
    WorkLogEntry,
)
from veriframe.stages.audio import generate_episode_audio
from veriframe.stages.critic import detect_temporal_spike_frames, verify_and_repair_frame
from veriframe.stages.director import direct_episode
from veriframe.stages.editor import assemble_episode
from veriframe.stages.scriptwriter import write_episode_script

app = typer.Typer(no_args_is_help=True, help="VeriFrame: Closed-loop AI anime production pipeline.")
console = Console()


async def _process_scene_keyframes(
    sem: asyncio.Semaphore,
    cfg: RunPodConfig,
    db: StateDB,
    bible: ShowBible,
    pool: ComfyWorkerPool,
    scene_shots: list[ShotSpec],
    ep_dir: Path,
) -> None:
    """Render and Critic-verify shots in a scene sequentially to preserve cut-to-cut continuity."""
    async with sem:
        kf_dir = ep_dir / "keyframes"
        repair_dir = ep_dir / "repairs"
        prev_approved_frame: Path | None = None

        async def _inpaint_cb(
            img_path: Path, mask_path: Path, prompt: str, denoise: float, attempt: int
        ) -> Path:
            return await pool.inpaint_region(
                image_path=img_path,
                mask_path=mask_path,
                repair_prompt=prompt,
                denoise=denoise,
                attempt_num=attempt,
                output_dir=repair_dir,
            )

        for shot in scene_shots:
            existing = db.get_shot(shot.shot_id)
            if (
                existing
                and existing.get("status")
                in ("keyframe_approved", "keyframe_approved_with_warnings", "animated")
                and existing.get("best_frame_path")
                and Path(existing["best_frame_path"]).exists()
            ):
                prev_approved_frame = Path(existing["best_frame_path"])
                continue

            raw_kf = kf_dir / f"{shot.shot_id}_raw.png"
            await pool.render_keyframe(shot, raw_kf)

            best_frame, report = await verify_and_repair_frame(
                cfg=cfg,
                db=db,
                shot=shot,
                bible=bible,
                initial_frame_path=raw_kf,
                work_dir=repair_dir,
                inpaint_fn=_inpaint_cb,
                prev_frame_path=prev_approved_frame,
            )
            prev_approved_frame = best_frame
            console.log(
                f"[cyan]{shot.shot_id}[/cyan] keyframe verified | score={report.score:.2f} | "
                f"remaining_defects={len(report.defects)}"
            )


async def _animate_all_shots(
    db: StateDB,
    pool: ComfyWorkerPool,
    shot_list: ShotList,
    ep_dir: Path,
) -> None:
    """Dispatch approved keyframes to LTX-2.5 (workhorse) or Wan 2.2 (hero) in parallel."""
    clip_dir = ep_dir / "clips"

    async def _run_one(shot: ShotSpec) -> None:
        record = db.get_shot(shot.shot_id)
        if not record or not record.get("best_frame_path"):
            raise RuntimeError(f"Shot {shot.shot_id} has no approved keyframe in StateDB.")

        if (
            record.get("status") == "animated"
            and record.get("video_path")
            and Path(record["video_path"]).exists()
        ):
            return

        clip_out = clip_dir / f"{shot.shot_id}.mp4"
        await pool.animate_shot(shot, record["best_frame_path"], clip_out)

        spikes = detect_temporal_spike_frames(clip_out)
        if spikes:
            console.log(
                f"[yellow]Warning:[/yellow] {shot.shot_id} optical-flow spike on frames {spikes}"
            )

        db.set_shot_video(shot.shot_id, str(clip_out))
        console.log(f"[green]{shot.shot_id}[/green] animated ({shot.render_tier})")

    await asyncio.gather(*[_run_one(s) for s in shot_list.shots])


async def _run_production(
    cfg: RunPodConfig,
    show_id: str,
    episode_id: str,
    work_log_path: Path,
    worker_urls: list[str] | None,
    tts_url: str,
) -> Path:
    show_dir = Path("workspace/shows") / show_id
    ep_dir = show_dir / episode_id
    ep_dir.mkdir(parents=True, exist_ok=True)

    bible_path = show_dir / "show_bible.json"
    if not bible_path.exists():
        raise FileNotFoundError(
            f"Missing {bible_path}. Run `veriframe init-show {show_id}` first."
        )

    bible = ShowBible.model_validate_json(bible_path.read_text(encoding="utf-8"))
    work_log = WorkLogEntry.model_validate_json(work_log_path.read_text(encoding="utf-8"))
    db = StateDB(show_dir / "state.db")

    script_path = ep_dir / "episode_script.json"
    if script_path.exists():
        console.log("[bold]1/6 Scriptwriter:[/bold] Loading existing episode_script.json")
        script = EpisodeScript.model_validate_json(script_path.read_text(encoding="utf-8"))
    else:
        console.log("[bold]1/6 Scriptwriter:[/bold] Adapting work log into 4-act anime script...")
        script = await write_episode_script(cfg, bible, work_log, episode_id, ep_dir)

    shot_list_path = ep_dir / "shot_list.json"
    if shot_list_path.exists():
        console.log("[bold]2/6 Director:[/bold] Loading existing shot_list.json")
        shot_list = ShotList.model_validate_json(shot_list_path.read_text(encoding="utf-8"))
    else:
        console.log("[bold]2/6 Director:[/bold] Breaking scenes into camera shots...")
        shot_list = await direct_episode(cfg, bible, script, ep_dir, db)

    console.log("[bold]3/6 Audio Dept:[/bold] Generating dialogue stems & locking shot timings...")
    shot_list = await generate_episode_audio(cfg, bible, shot_list, ep_dir, db, tts_url=tts_url)

    pool = ComfyWorkerPool(cfg, worker_urls=worker_urls)
    scenes_grouped: dict[str, list[ShotSpec]] = defaultdict(list)
    for shot in shot_list.shots:
        scenes_grouped[shot.scene_id].append(shot)

    console.log("[bold]4/6 Art & Critic Dept:[/bold] Rendering keyframes + 2-try defect repair...")
    sem = asyncio.Semaphore(cfg.max_parallel_workers)
    await asyncio.gather(
        *[
            _process_scene_keyframes(sem, cfg, db, bible, pool, shots, ep_dir)
            for shots in scenes_grouped.values()
        ]
    )

    console.log("[bold]5/6 Animation Dept:[/bold] Rendering clips across RunPod workers...")
    await _animate_all_shots(db, pool, shot_list, ep_dir)

    console.log("[bold]6/6 Editor:[/bold] Stitching shots & mastering audio to -14 LUFS...")
    master_mp4 = await assemble_episode(cfg, shot_list, ep_dir, db)
    return master_mp4


@app.command("init-show")
def init_show(show_id: str = typer.Argument(..., help="Slug for your series, e.g. devlog_chronicles")) -> None:
    """Scaffold a starter ShowBible and sample WorkLogEntry JSON for a new series."""
    show_dir = Path("workspace/shows") / show_id
    show_dir.mkdir(parents=True, exist_ok=True)

    bible_file = show_dir / "show_bible.json"
    if not bible_file.exists():
        starter_bible = ShowBible(
            show_id=show_id,
            title="Build Log: Zero to Ship",
            style_prompt="modern 2D anime cel-shaded style, crisp lineart, dramatic rim lighting, Makoto Shinkai inspired backgrounds, 16:9",
            negative_prompt="photorealistic, 3d render, blurry, deformed hands, extra fingers, watermark, text",
            characters=[
                CharacterRef(
                    character_id="dev",
                    name="Manny",
                    visual_description="young male systems engineer, tired eyes, dark hoodie, dual-monitor glow, sharp expression",
                    lora_name=None,
                    voice_ref_path=None,
                    reference_images=[],
                ),
                CharacterRef(
                    character_id="ai_core",
                    name="Vex",
                    visual_description="holographic anime AI avatar, glowing cyan visor, sleek jacket, smug posture",
                    lora_name=None,
                    voice_ref_path=None,
                    reference_images=[],
                ),
            ],
        )
        bible_file.write_text(starter_bible.model_dump_json(indent=2), encoding="utf-8")

    log_file = show_dir / "sample_work_log.json"
    if not log_file.exists():
        starter_log = WorkLogEntry(
            log_id="log_001",
            session_date="2026-12-05",
            project_name="VeriFrame",
            goal="Wire up the closed-loop Critic and RunPod worker pool",
            what_happened=[
                "Built the SQLite state machine with a strict 2-attempt cap per defect",
                "Hit a foreign key crash during testing because shots were not registered before defect logging",
                "Wired Qwen3-VL bounding-box localization into feathered OpenCV masks",
                "Configured parallel ComfyUI workers to target 20-minute anime episodes in one hour",
            ],
            funny_or_chaotic_moments=[
                "Accidentally saved scriptwriter.py in the parent folder and wondered why Python could not import it"
            ],
            raw_notes_or_excerpts="Testing Tier 1 CV checks and feathered mask generation on Linux.",
        )
        log_file.write_text(starter_log.model_dump_json(indent=2), encoding="utf-8")

    console.print(f"[green]Initialized show at[/green] {show_dir}")
    console.print(f"Edit [bold]{bible_file}[/bold] and [bold]{log_file}[/bold] to customize your cast and session.")


@app.command("produce")
def produce(
    show_id: str = typer.Option(..., "--show", "-s", help="Show ID inside workspace/shows/"),
    episode_id: str = typer.Option("ep01", "--episode", "-e", help="Episode ID, e.g. ep01"),
    work_log: Path = typer.Option(..., "--log", "-l", help="Path to WorkLogEntry JSON file"),
    config_path: Path = typer.Option("configs/runpod.yaml", "--config", "-c"),
    workers: str = typer.Option(
        "", "--workers", "-w", help="Comma-separated ComfyUI URLs for parallel RunPod pods"
    ),
    tts_url: str = typer.Option("http://127.0.0.1:8020", "--tts-url"),
) -> None:
    """Run the full end-to-end closed-loop episode production pipeline."""
    cfg = load_config(config_path)
    worker_list = [u.strip() for u in workers.split(",") if u.strip()] or None
    master = asyncio.run(
        _run_production(cfg, show_id, episode_id, work_log, worker_list, tts_url)
    )
    console.print(f"\n[bold green]Episode Master Ready:[/bold green] {master}")


@app.command("status")
def status(show_id: str = typer.Argument(..., help="Show ID inside workspace/shows/")) -> None:
    """Inspect SQLite shot states, QC scores, and unresolved defects."""
    db_path = Path("workspace/shows") / show_id / "state.db"
    if not db_path.exists():
        raise typer.BadParameter(f"No state.db found at {db_path}")

    db = StateDB(db_path)
    with db._connect() as conn:
        rows = conn.execute(
            "SELECT shot_id, episode_id, status, best_score, duration_sec, unresolved_defects FROM shots ORDER BY shot_id"
        ).fetchall()

    table = Table(title=f"VeriFrame State: {show_id}")
    table.add_column("Shot ID", style="cyan")
    table.add_column("Episode")
    table.add_column("Status", style="bold")
    table.add_column("QC Score")
    table.add_column("Duration")
    table.add_column("Unresolved Defects")

    for r in rows:
        table.add_row(
            r["shot_id"],
            r["episode_id"],
            r["status"],
            f"{(r['best_score'] or 0.0):.2f}",
            f"{(r['duration_sec'] or 0.0):.1f}s",
            r["unresolved_defects"] or "[]",
        )
    console.print(table)

@app.command("ui")
def launch_ui(
    host: str = typer.Option("0.0.0.0", "--host"),
    port: int = typer.Option(8000, "--port"),
) -> None:
    """Launch the VeriFrame Studio Web UI & Director Collaboration Room."""
    import uvicorn

    console.print(f"[bold cyan]VeriFrame Studio running at[/bold cyan] http://127.0.0.1:{port}")
    uvicorn.run("veriframe.ui:app", host=host, port=port, reload=False)

if __name__ == "__main__":
    app()