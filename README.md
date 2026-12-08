# VeriFrame

A RunPod animation pipeline with sequential planning, image review, animation and editing.
The default target is a 4.5-minute story (accepted range: 4–5 minutes).

## Production order

1. Generate a complete 5–7 scene script with explicit scene budgets. Invalid drafts are saved and retried up to three times.
2. Direct scenes one at a time. Validate dialogue word order and speaker assignments; retain full action, location, lighting and character descriptions in prompts.
3. Synthesize and measure audio one shot at a time. Preserve planned holds and all spoken audio. Lines exceeding 12 seconds need a natural phrase split; full episodes outside 240–300 seconds stop before image generation.
4. Render two single-image candidates sequentially and audit them. Select a passing candidate or try bounded local repairs. Invalid critic responses, failed scores and moderate/critical defects stop production.
5. Finish one shot before starting another. Shots longer than six seconds use balanced continuation segments, each initialized from the preceding segment's last frame. Check motion spikes and exit-frame quality before continuing.
6. Mux full-length dialogue with padded silence, concatenate shots, normalize audio and verify final runtime.

A file lock prevents simultaneous Studio/CLI production or edits in the same checkout. Run Studio with **one Uvicorn worker** so status and Stop controls reach the task-owning process. Do not run independent producers from another checkout against these same ComfyUI servers.

## RunPod

From `/workspace/veriframe`, keep your existing model files, ComfyUI instances, Ollama and TTS service. Install the package and start Studio:

```bash
cd /workspace/veriframe || exit 1
/opt/venv/bin/python -m pip install -e .
/opt/venv/bin/python -m uvicorn veriframe.ui:app --host 0.0.0.0 --port 8000 --workers 1
```

Use the Studio runtime field (4.5 minutes by default). Existing work-log JSON used from the CLI must set `target_runtime_minutes` between 4 and 5; the obsolete 20-minute value is rejected.

Set ComfyUI worker URLs to:

```text
http://127.0.0.1:8188,http://127.0.0.1:8189
```

Generate and read the script first. In Sequential Production, run:

1. **Test first shot image** (also measures that shot's audio).
2. **Test first shot clip**.
3. **Test first connected scene**.
4. **Render full episode** after reviewing the scene.

Changing the dropdown does not start production; click Run selected step. Stop production cancels the active Studio task; a ComfyUI job being polled is removed/interrupted by ID. It does not clear unrelated jobs. A stop during a remote submission can require checking that worker's queue before restarting.

Planning and render requests return immediately. Duplicate production requests return HTTP 409. The `/render` API defaults to `mode: "frame"`; other modes are `shot`, `scene` and `episode`. The `/stop` endpoint is POST on the same episode route.

## Both GPUs

The worker pool alternates requests between the two supplied endpoints, with only one generation request active at once. Images are uploaded to the endpoint that will actually execute their workflow. Both workers must have the same checkpoints and custom nodes.

This is **not tensor parallelism**: neither supplied ComfyUI graph splits an individual diffusion job over two GPUs. Ollama independently decides how to place its language/vision models. TTS uses its existing server configuration. Simultaneous use of both GPUs for every operation is not implemented by these workflows.

Ollama requests use `keep_alive=0` to release their models after completion. ComfyUI receives `/free` after a completed job when `render.release_comfy_memory` is true; this trades reload time for reduced contention. Monitor the pod's actual VRAM usage, especially the separate TTS server, before a full episode.

## Continuity and review limits

For a same-camera continuation, set `continue_previous_shot: true`; the next shot conditions on the previous exit frame. Intentional camera cuts use a fresh composition. Character references are supplied to the visual critic, rather than feeding an entire cast collage into img2img. This does **not** add IP-Adapter or guarantee identity-locking; a dedicated identity-conditioning workflow remains a possible next step after inspecting the first scene.

The critic and optical-flow checks are heuristics, not a guarantee of attractive images, perfect anatomy or smooth movement. Motion spikes can flag intentional fast action; inspect a flagged clip before changing thresholds. Segment continuation can still produce motion discontinuities. No lip-sync model, ambient soundtrack, music generation or J/L-cut audio editing is added in this change.

## Files and resume behavior

- `episode_script.json`, `shot_list.json`: approved planning inputs.
- `script_draft_*.txt`, `director_scene_*_attempt_*.txt`: diagnostic drafts.
- `timing_report.json`, `timed_shot_list.json`: measured timings for the selected run.
- `audio/<fingerprint>/`: speech cache with content hashes.
- `renders/<shot_id>/<fingerprint>/`: candidate images, QC reports, video segments and exit frames.
- `muxed_shots/`: playable clips with audio.

New fingerprints include prompts, bible, configuration, workflow/source code, reference-file contents and the preceding same-scene clip. Old filename-only caches are not trusted. Preview images are reused for animation when these inputs match. Complete shots resume only when their recorded file hashes match. Rendered episode assets remain gitignored.

## Validation

```bash
python -m pip install -e . pytest
python -m pytest -q
```

Tests use mocked model services and real FFmpeg fixtures. They do not download models or prove GPU rendering quality. A real RunPod scene test is required before a full episode.
