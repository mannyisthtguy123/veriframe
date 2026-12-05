#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PERSIST_ROOT="/workspace/veriframe_data"

echo "==> Setting up persistent storage on /workspace..."
mkdir -p "${PERSIST_ROOT}/models" "${PERSIST_ROOT}/shows"

if [ -d "${REPO_DIR}/workspace" ] && [ ! -L "${REPO_DIR}/workspace" ]; then
    cp -rn "${REPO_DIR}/workspace/." "${PERSIST_ROOT}/" || true
    rm -rf "${REPO_DIR}/workspace"
fi
ln -sfn "${PERSIST_ROOT}" "${REPO_DIR}/workspace"

echo "==> Installing system dependencies (ffmpeg)..."
if ! command -v ffmpeg >/dev/null 2>&1; then
    apt-get update -qq && apt-get install -y -qq ffmpeg
fi

echo "==> Setting up Python environment..."
cd "${REPO_DIR}"
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip -q
pip install -e . -q

echo "==> Starting Ollama & verifying LLM/VLM crew..."
if command -v ollama >/dev/null 2>&1; then
    pgrep -x ollama >/dev/null || (nohup ollama serve >/tmp/ollama.log 2>&1 & sleep 3)
    ollama pull qwen3.8:27b
    ollama pull qwen3-vl:32b
else
    echo "WARNING: ollama binary not found. Install Ollama or point ollama_url in configs/runpod.yaml to your LLM endpoint."
fi

echo ""
echo "VeriFrame RunPod environment ready!"
echo "Next steps:"
echo "  source .venv/bin/activate"
echo "  veriframe init-show my_anime"
echo "  veriframe produce --show my_anime --episode ep01 --log workspace/shows/my_anime/sample_work_log.json"