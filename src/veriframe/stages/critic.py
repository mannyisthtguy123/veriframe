from __future__ import annotations

from collections.abc import Awaitable, Callable
from pathlib import Path
import re
import cv2
import numpy as np
from ollama import AsyncClient
from PIL import Image
from pydantic import BaseModel, Field

from veriframe.config import RunPodConfig
from veriframe.db import StateDB
from veriframe.schema import CriticDefect, CriticReport, ShotSpec, ShowBible

InpaintCallback = Callable[[Path, Path, str, float, int], Awaitable[Path]]

SYSTEM_CRITIC = """You are an anime visual continuity and quality-control auditor.
Inspect the candidate frame against the shot prompt, character descriptions, and any provided reference sheets or previous-shot exit frame.
Rules:
- A distinct extra person that can be removed without changing the intended people is a LOCAL composition defect. Give a tight box covering that extra person and request background reconstruction there. Do not use a full-frame box for an isolated extra.
- Reference images identify appearance, not camera position or pose. Do not invent identity mismatches for naturally occluded details.

- Account for scene lighting: blue highlights on black hair under blue night lighting are not by themselves an identity defect.
- Do not infer fused fingers merely because fingers are small or naturally occluded; report visible anatomical errors.
- Each defect box must satisfy 0 <= x1 < x2 <= image width and 0 <= y1 < y2 <= image height.
- Flag panel grids, duplicate views, wrong composition or missing requested action as global composition defects. Flag ONLY clear defects: extra/fused fingers or limbs (anatomy), wrong hair/eye/outfit colors or face drift (identity), background or lighting mismatch across consecutive shots (continuity), or melted textures/artifacts (artifact).
- Set scope='local' when a defect can be fixed by inpainting a specific bounding box.
- Set scope='global' ONLY when the entire framing, camera angle, or character layout is wrong.
- For every defect, provide exact pixel coordinates [x1, y1, x2, y2] in bbox_2d and a concise, concrete repair_prompt describing what that region should look like.
- Set passed=true ONLY if there are zero critical or moderate defects and overall quality score >= 0.70."""


class ContinuityPlan(BaseModel):
    same_environment: bool = Field(
        description="True if this shot continues in the exact same room/street/lighting as the previous clip"
    )
    use_prev_exit_frame: bool = Field(
        description="True to condition the next keyframe directly on the previous clip's final frame"
    )
    denoise_strength: float = Field(
        ge=0.40,
        le=0.78,
        description="0.48-0.58 for subtle angle/expression continuation; 0.65-0.75 for wider camera cuts",
    )
    locked_visual_prompt: str = Field(
        description="Concrete visual prompt preserving exact wardrobe, hair, lighting, and 1880s setting from the images"
    )


def _clamp_bbox(bbox: list[int], width: int, height: int) -> list[int]:
    x1, y1, x2, y2 = bbox
    left, right = sorted((x1, x2))
    top, bottom = sorted((y1, y2))
    left, right = max(0, left), min(width, right)
    top, bottom = max(0, top), min(height, bottom)
    if right <= left or bottom <= top:
        raise ValueError(
            f"Critic returned an off-image defect box {bbox} "
            f"for {width}x{height}; refusing an invalid repair mask."
        )
    return [left, top, right, bottom]


def extract_last_frame(video_path: str | Path, out_image_path: str | Path) -> Path | None:
    """Extract the final rendered frame of a completed MP4 clip for chronological conditioning."""
    vp = Path(video_path)
    if not vp.exists() or vp.stat().st_size == 0:
        return None
    cap = cv2.VideoCapture(str(vp))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, total - 1))
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        return None
    out = Path(out_image_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), frame)
    return out


async def plan_next_shot_continuity(
    cfg: RunPodConfig,
    next_shot: ShotSpec,
    bible: ShowBible,
    prev_clip_exit_frame: str | Path | None = None,
    storyboard_page_path: str | Path | None = None,
) -> tuple[Path | None, float, str]:
    char_map = {c.character_id: c for c in bible.characters}
    char_refs: list[Path] = []
    panel_refs: list[Path] = []
    char_descs: list[str] = []

    for cid in next_shot.characters_present:
        c = char_map.get(cid)
        if not c:
            continue
        char_descs.append(f"- {c.name} ({cid}): {c.visual_description}")
        for r in c.reference_images[:1]:
            rp = Path(r)
            if rp.exists() and rp not in char_refs:
                char_refs.append(rp)
            pc = rp.parent / "panels" / f"{cid}.png"
            if pc.exists():
                panel_refs.append(pc)

    prev_path = (
        Path(prev_clip_exit_frame)
        if prev_clip_exit_frame and Path(prev_clip_exit_frame).exists()
        else None
    )
    sb_path = (
        Path(storyboard_page_path)
        if storyboard_page_path and Path(storyboard_page_path).exists()
        else None
    )
    char_ref = panel_refs[0] if panel_refs else (char_refs[0] if char_refs else None)
    default_ref = prev_path or char_ref
    default_denoise = 0.58 if prev_path else 0.70

    if default_ref is None:
        return None, 1.0, next_shot.visual_prompt

    images: list[str] = []
    guide: list[str] = []
    if prev_path:
        images.append(str(prev_path))
        guide.append(f"Image {len(images)}: Immediately preceding shot frame in this scene.")
    if sb_path:
        images.append(str(sb_path))
        guide.append(f"Image {len(images)}: 6-Panel Anime Production Storyboard Page showing sequence flow.")
    for ref in char_refs:
        images.append(str(ref))
        guide.append(f"Image {len(images)}: Labeled Cast Lineup Sheet ({ref.name}).")

    prompt = (
        f"{chr(10).join(guide)}\n"
        f"Locked Art Style: {bible.style_prompt}\n"
        f"Characters Present:\n{chr(10).join(char_descs) or '- Environment shot'}\n"
        f"Next Shot: {next_shot.shot_id} ({next_shot.framing}, {next_shot.camera_motion})\n"
        f"Draft Prompt: {next_shot.visual_prompt}\n"
        "Maintain the exact Heavenly Delusion anime art style, character outfits, hair, lighting, and 1880s setting. "
        "Describe ONLY a single clean borderless 16:9 anime frame with NO panel borders, camera arrows, or text boxes. "
        "Return valid ContinuityPlan JSON only."
    )

    client = AsyncClient(host=cfg.ollama_url, timeout=300.0)
    kw = dict(
        model=cfg.models.critic_vlm,
        keep_alive=0,
        messages=[
            {"role": "system", "content": "You are an anime continuity director. Return valid ContinuityPlan JSON only."},
            {"role": "user", "content": prompt, "images": images},
        ],
        format=ContinuityPlan.model_json_schema(),
        options={"temperature": 0.15, "num_predict": 512, "num_ctx": 16384},
    )
    try:
        try:
            resp = await client.chat(**kw, think=False)
        except TypeError:
            resp = await client.chat(**kw)
        raw = re.sub(r"<think>[\s\S]*?</think>", "", (resp.message.content or "")).strip()
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw).strip()
        if raw and not raw.startswith("{"):
            m = re.search(r"\{[\s\S]*\}", raw)
            if m:
                raw = m.group(0)
        plan = ContinuityPlan.model_validate_json(raw)
        chosen = prev_path if (plan.use_prev_exit_frame and prev_path) else (char_ref or prev_path)
        lp = (
            plan.locked_visual_prompt
            if bible.style_prompt in plan.locked_visual_prompt
            else f"{bible.style_prompt}, {plan.locked_visual_prompt}"
        )
        return chosen, plan.denoise_strength, lp
    except Exception:
        return default_ref, default_denoise, next_shot.visual_prompt


def build_feathered_mask(
    image_path: str | Path,
    bbox_2d: list[int],
    mask_out_path: str | Path,
    pad_ratio: float = 0.12,
    blur_kernel: int = 31,
) -> Path:
    """Convert a [x1, y1, x2, y2] defect box into a padded, Gaussian-feathered grayscale mask."""
    with Image.open(image_path) as img:
        width, height = img.size

    x1, y1, x2, y2 = _clamp_bbox(bbox_2d, width, height)
    pad_x = int((x2 - x1) * pad_ratio)
    pad_y = int((y2 - y1) * pad_ratio)

    mx1 = max(0, x1 - pad_x)
    my1 = max(0, y1 - pad_y)
    mx2 = min(width, x2 + pad_x)
    my2 = min(height, y2 + pad_y)

    mask = np.zeros((height, width), dtype=np.uint8)
    mask[my1:my2, mx1:mx2] = 255

    k = blur_kernel if blur_kernel % 2 == 1 else blur_kernel + 1
    mask = cv2.GaussianBlur(mask, (k, k), 0)

    out_path = Path(mask_out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), mask)
    return out_path


def tier1_fast_check(
    frame_path: str | Path,
    prev_frame_path: str | Path | None = None,
    min_std: float = 12.0,
    min_sharpness: float = 35.0,
    min_hist_corr: float = 0.55,
) -> tuple[bool, list[CriticDefect]]:
    """Millisecond NumPy/OpenCV checks before waking up the VLM."""
    img = cv2.imread(str(frame_path))
    if img is None:
        raise FileNotFoundError(f"Frame unreadable: {frame_path}")

    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    defects: list[CriticDefect] = []

    # 1. Blank / solid-color corruption check
    if float(np.std(gray)) < min_std:
        defects.append(
            CriticDefect(
                defect_id="blank_or_flat_frame",
                defect_type="artifact",
                scope="global",
                severity="critical",
                bbox_2d=[0, 0, w, h],
                description="Frame has near-zero pixel variance (solid/corrupted render).",
                repair_prompt="full anime scene matching shot prompt",
            )
        )
        return False, defects

    # 2. Extreme blur / un-converged diffusion check
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if lap_var < min_sharpness:
        defects.append(
            CriticDefect(
                defect_id="blurry_render",
                defect_type="artifact",
                scope="global",
                severity="moderate",
                bbox_2d=[0, 0, w, h],
                description=f"Frame sharpness too low (Laplacian variance={lap_var:.1f}).",
                repair_prompt="crisp cel-shaded anime linework and sharp details",
            )
        )

    # 3. Scene lighting / palette continuity against previous shot exit frame
    if prev_frame_path and Path(prev_frame_path).exists():
        prev_img = cv2.imread(str(prev_frame_path))
        if prev_img is not None:
            hsv_curr = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            hsv_prev = cv2.cvtColor(prev_img, cv2.COLOR_BGR2HSV)
            hist_curr = cv2.calcHist([hsv_curr], [0, 1], None, [32, 32], [0, 180, 0, 256])
            hist_prev = cv2.calcHist([hsv_prev], [0, 1], None, [32, 32], [0, 180, 0, 256])
            cv2.normalize(hist_curr, hist_curr)
            cv2.normalize(hist_prev, hist_prev)
            corr = float(cv2.compareHist(hist_prev, hist_curr, cv2.HISTCMP_CORREL))
            if corr < min_hist_corr:
                defects.append(
                    CriticDefect(
                        defect_id="palette_shift",
                        defect_type="continuity",
                        scope="global",
                        severity="moderate",
                        bbox_2d=[0, 0, w, h],
                        description=f"Color/lighting shifted sharply from previous shot (corr={corr:.2f}).",
                        repair_prompt="consistent scene color palette and lighting matching previous cut",
                    )
                )

    return len(defects) == 0, defects


def detect_temporal_spike_frames(
    video_path: str | Path,
    z_threshold: float = 3.2,
) -> list[int]:
    """Scan an animated clip with Farneback optical flow to pinpoint sudden glitch/morph frames."""
    cap = cv2.VideoCapture(str(video_path))
    ret, prev = cap.read()
    if not ret:
        cap.release()
        raise ValueError(f"Unreadable animated clip: {video_path}")

    prev_gray = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)
    magnitudes: list[float] = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        flow = cv2.calcOpticalFlowFarneback(
            prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
        )
        mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        magnitudes.append(float(np.mean(mag)))
        prev_gray = gray

    cap.release()
    if len(magnitudes) < 4:
        return []

    arr = np.array(magnitudes, dtype=np.float32)
    diffs = np.abs(np.diff(arr))
    std = float(np.std(diffs))
    if std < 1e-6:
        return []

    z_scores = (diffs - float(np.mean(diffs))) / std
    # +2 offsets diff index back to the target frame index in the clip
    return [int(idx + 2) for idx, z in enumerate(z_scores) if z > z_threshold]


async def tier2_vlm_audit(
    cfg: RunPodConfig,
    frame_path: str | Path,
    shot: ShotSpec,
    bible: ShowBible,
    prev_frame_path: str | Path | None = None,
) -> CriticReport:
    """Semantic VLM inspection returning structured defects with clamped pixel bbox_2d."""
    with Image.open(frame_path) as img:
        width, height = img.size

    image_inputs: list[str] = [str(frame_path)]
    ref_notes: list[str] = ["Image 1: Candidate frame to audit."]

    char_map = {c.character_id: c for c in bible.characters}
    for cid in shot.characters_present:
        char = char_map.get(cid)
        if not char:
            continue
        for ref_img in char.reference_images[:1]:
            if Path(ref_img).exists() and ref_img not in image_inputs:
                image_inputs.append(ref_img)
                ref_notes.append(
                    f"Image {len(image_inputs)}: Appearance reference associated with character {cid!r}. "
                    f"Canonical description: {char.visual_description}. "
                    "This may be a single-character frame or a shared cast sheet. "
                    "For a shared sheet, use only the correctly labeled character. "
                    "Do not transfer another person's features or copy reference pose, camera, or lighting. "
                    "If the reference conflicts with the canonical description, report the conflict explicitly; "
                    "do not invent replacement clothing or hairstyles."
                )

    if prev_frame_path and Path(prev_frame_path).exists():
        image_inputs.append(str(prev_frame_path))
        ref_notes.append(
            f"Image {len(image_inputs)}: Final frame of previous shot in same scene for continuity."
        )

    prompt = f"""Image Guide:
{chr(10).join(ref_notes)}

Shot ID: {shot.shot_id} | Framing: {shot.framing} | Camera: {shot.camera_motion}
Visual Prompt: {shot.visual_prompt}
Image Dimensions: {width}x{height}

Audit Image 1 and return a CriticReport JSON."""

    client = AsyncClient(host=cfg.ollama_url, timeout=300.0)
    report: CriticReport | None = None
    for attempt in range(3):
        temp = 0.1 + (attempt * 0.15)
        chat_kwargs = dict(
            model=cfg.models.critic_vlm,
        keep_alive=0,
            messages=[
                {"role": "system", "content": SYSTEM_CRITIC},
                {"role": "user", "content": prompt, "images": image_inputs},
            ],
            format=CriticReport.model_json_schema(),
            options={"temperature": temp, "num_predict": 1024, "num_ctx": 16384},
        )
        try:
            response = await client.chat(**chat_kwargs, think=False)
        except TypeError:
            response = await client.chat(**chat_kwargs)

        raw = (response.message.content or "").strip()
        raw = re.sub(r"<think>[\s\S]*?</think>", "", raw).strip()
        if raw.startswith("```"):
            raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw).strip()
        if raw and not raw.startswith("{"):
            m = re.search(r"\{[\s\S]*\}", raw)
            if m:
                raw = m.group(0)
        if not raw:
            continue
        try:
            candidate_report = CriticReport.model_validate_json(raw)
            for defect in candidate_report.defects:
                x1, y1, x2, y2 = defect.bbox_2d
                # Clip valid, overlapping boxes; reject empty/off-image boxes below.
                if x1 < x2 and y1 < y2:
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(width, x2), min(height, y2)
                    defect.bbox_2d = [x1, y1, x2, y2]
                if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                    raise ValueError(
                        f"Defect {defect.defect_id} has invalid box "
                        f"{defect.bbox_2d}. Image 1 is {width}x{height} pixels. "
                        f"Require 0 <= x1 < x2 <= {width} and "
                        f"0 <= y1 < y2 <= {height}. "
                        "Use coordinates of Image 1, not the reference images."
                    )
            report = candidate_report
            break
        except ValueError as exc:
            report = None
            prompt += (
                "\nYour previous report was invalid: " + str(exc) +
                "\nReturn a complete corrected report. Reinspect Image 1. "
                "Do not remove a real defect merely to make the report pass."
            )
            if attempt == 2:
                raise RuntimeError(
                    f"Critic report invalid after three attempts: {exc}"
                ) from exc
            continue

    if report is None:
        raise RuntimeError("Visual critic returned invalid JSON after three attempts; review required.")

    for d in report.defects:
        d.bbox_2d = _clamp_bbox(d.bbox_2d, width, height)
    return report


async def audit_frame(
    cfg: RunPodConfig,
    frame_path: str | Path,
    shot: ShotSpec,
    bible: ShowBible,
    prev_frame_path: str | Path | None = None,
    check_palette: bool = True,
) -> CriticReport:
    """Run Tier 1 CV checks first; proceed to Tier 2 VLM only if Tier 1 passes."""
    t1_ok, t1_defects = tier1_fast_check(frame_path, prev_frame_path=prev_frame_path if check_palette else None)
    if not t1_ok:
        return CriticReport(passed=False, score=0.25, defects=t1_defects)
    return await tier2_vlm_audit(cfg, frame_path, shot, bible, prev_frame_path=prev_frame_path)


async def verify_and_repair_frame(
    cfg: RunPodConfig,
    db: StateDB,
    shot: ShotSpec,
    bible: ShowBible,
    initial_frame_path: str | Path,
    work_dir: str | Path,
    inpaint_fn: InpaintCallback,
    prev_frame_path: str | Path | None = None,
    check_palette: bool = True,
) -> tuple[Path, CriticReport]:
    """Closed-loop frame QA enforcing max 2 repair attempts per specific defect."""
    work_path = Path(work_dir)
    work_path.mkdir(parents=True, exist_ok=True)

    best_frame = Path(initial_frame_path)
    report = await audit_frame(cfg, best_frame, shot, bible, prev_frame_path=prev_frame_path, check_palette=check_palette)
    best_score = report.score
    db.promote_frame_if_better(shot.shot_id, str(best_frame), best_score)

    if report_passes(report, cfg.render.pass_score_threshold):
        db.set_shot_status(shot.shot_id, "keyframe_approved", unresolved_defects=[])
        return best_frame, report

    unresolved: list[dict] = []
    local_defects = [d for d in report.defects if d.scope == "local"]
    global_defects = [d for d in report.defects if d.scope == "global"]

    for d in global_defects:
        unresolved.append(d.model_dump())

    for defect in local_defects:
        resolved = False
        while db.can_retry_defect(
            shot.shot_id, defect.defect_id, max_attempts=cfg.render.max_attempts_per_defect
        ):
            attempt_num = db.defect_attempt_count(shot.shot_id, defect.defect_id) + 1
            denoise = 0.55 if attempt_num == 1 else 0.72

            mask_path = build_feathered_mask(
                best_frame,
                defect.bbox_2d,
                work_path / f"{shot.shot_id}_{defect.defect_id}_mask{attempt_num}.png",
            )
            candidate_path = await inpaint_fn(
                best_frame,
                mask_path,
                defect.repair_prompt,
                denoise,
                attempt_num,
            )

            recheck = await audit_frame(
                cfg, candidate_path, shot, bible, prev_frame_path=prev_frame_path, check_palette=check_palette
            )
            still_present = any(d.defect_id == defect.defect_id for d in recheck.defects)
            cleared = not still_present

            db.record_defect_attempt(
                shot_id=shot.shot_id,
                defect_id=defect.defect_id,
                bbox_2d=defect.bbox_2d,
                repair_prompt=defect.repair_prompt,
                candidate_path=str(candidate_path),
                score=recheck.score,
                cleared=cleared,
            )

            if (report_passes(recheck, cfg.render.pass_score_threshold)
                    or recheck.score > best_score):
                best_frame = Path(candidate_path)
                best_score = recheck.score
                report = recheck
                db.promote_frame_if_better(shot.shot_id, str(best_frame), best_score)

            if cleared and report is recheck:
                resolved = True
                break

        if not resolved:
            unresolved.append(defect.model_dump())

    unresolved = [d.model_dump() for d in report.defects]
    final_status = "keyframe_approved" if report_passes(report, cfg.render.pass_score_threshold) else "needs_review"
    db.set_shot_status(shot.shot_id, final_status, unresolved_defects=unresolved)
    return best_frame, report


def report_passes(report: CriticReport, threshold: float) -> bool:
    return (report.passed and report.score >= threshold
            and not any(d.severity in {"moderate", "critical"} for d in report.defects))
