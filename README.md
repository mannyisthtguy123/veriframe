# VeriFrame

A closed-loop, self-verifying AI animation pipeline built to produce episodic animated series for YouTube.

Unlike open-loop commercial video generators that force blind re-rolls whenever a hand melts or a character drifts off-model, VeriFrame runs every generated frame through an automated visual compliance loop (**Generate → Inspect → Localize → Repair → Re-verify**) anchored to a locked Show Bible.

## Key Features

- **Specialist Production Crew:** Separates workload across dedicated agents—**Scriptwriter**, **Director**, **Audio Engineer**, **Keyframe Artist**, **Animator**, and **QC Critic**—so no single model gets overloaded.
- **Two-Tier Defect Detection:** Pairs fast deterministic CV/NumPy checks (face embeddings, pose sanity, optical flow spikes, color continuity) with a Vision-Language Model (`Qwen3-VL`) that outputs pixel-level `bbox_2d` coordinates for defects.
- **Bounded Surgical Repair:** Applies targeted inpainting to broken regions with a strict **2-attempt cap per specific defect** and monotonic best-of-N promotion in SQLite so episodes never stall in infinite retry loops.
- **Local-to-RunPod Portability:** Switch between CPU mock testing, a local 16 GB VRAM workstation, and an 80 GB RunPod pod via YAML hardware profiles without changing pipeline code.

## Project Layout

```text
veriframe/
├── configs/profiles/       # Hardware & model profiles (mock_cpu, local_16gb, runpod_80gb)
├── workflows/              # Parameterized ComfyUI API-format .json graphs
├── src/veriframe/
│   ├── schema.py           # Pydantic contracts for ShowBible, Script, Shots, and Defects
│   ├── db.py               # SQLite state machine & 2-try-per-defect tracker
│   ├── stages/             # Scriptwriter, Director, Audio, Keyframe, Animate, Critic, Editor
│   └── backends/           # Ollama, ComfyUI HTTP/WS, and mock render adapters
├── scripts/                # RunPod bootstrap & model sync utilities
└── workspace/              # .gitignored runtime models, SQLite DBs, stems, and renders