#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PERSIST_ROOT="/workspace/veriframe_data"
COMFY_DIR="${PERSIST_ROOT}/ComfyUI"

export OLLAMA_MODELS="${PERSIST_ROOT}/ollama"
export HF_HOME="${PERSIST_ROOT}/hf_cache"

echo "==> 1/5 Linking persistent /workspace storage..."
mkdir -p "${PERSIST_ROOT}/shows" "${OLLAMA_MODELS}" "${HF_HOME}"

if [ -d "${REPO_DIR}/workspace" ] && [ ! -L "${REPO_DIR}/workspace" ]; then
    cp -rn "${REPO_DIR}/workspace/." "${PERSIST_ROOT}/" || true
    rm -rf "${REPO_DIR}/workspace"
fi
ln -sfn "${PERSIST_ROOT}" "${REPO_DIR}/workspace"

echo "==> 2/5 Installing system & Python packages..."
apt-get update -qq && apt-get install -y -qq ffmpeg git wget curl >/dev/null
cd "${REPO_DIR}"
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip -q
pip install -e . -q
pip install qwen-tts soundfile -q || true

echo "==> 3/5 Setting up ComfyUI & VideoHelperSuite on /workspace..."
if [ ! -d "${COMFY_DIR}" ]; then
    git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git "${COMFY_DIR}"
    pip install -r "${COMFY_DIR}/requirements.txt" -q
fi
if [ ! -d "${COMFY_DIR}/custom_nodes/ComfyUI-VideoHelperSuite" ]; then
    git clone --depth 1 https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite.git \
        "${COMFY_DIR}/custom_nodes/ComfyUI-VideoHelperSuite"
    pip install -r "${COMFY_DIR}/custom_nodes/ComfyUI-VideoHelperSuite/requirements.txt" -q
fi

mkdir -p "${COMFY_DIR}/models/diffusion_models" \
         "${COMFY_DIR}/models/checkpoints" \
         "${COMFY_DIR}/models/text_encoders" \
         "${COMFY_DIR}/models/vae"

dl_if_missing() {
    local url="$1"
    local dest="$2"
    if [ ! -f "${dest}" ]; then
        echo "    Downloading $(basename "${dest}")..."
        wget -q --show-progress -c -O "${dest}" "${url}"
    fi
}

echo "==> 4/5 Verifying ComfyUI model weights..."
# Qwen-Image-2512 FP8 + CLIP + VAE
dl_if_missing "https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI/resolve/main/split_files/diffusion_models/qwen_image_2512_fp8_e4m3fn.safetensors" \
    "${COMFY_DIR}/models/diffusion_models/qwen_image_2512_fp8_e4m3fn.safetensors"
dl_if_missing "https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI/resolve/main/split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors" \
    "${COMFY_DIR}/models/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors"
dl_if_missing "https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI/resolve/main/split_files/vae/qwen_image_vae.safetensors" \
    "${COMFY_DIR}/models/vae/qwen_image_vae.safetensors"

# LTX-Video Workhorse + T5-XXL
dl_if_missing "https://huggingface.co/Lightricks/LTX-Video/resolve/main/ltxv-13b-0.9.7-distilled.safetensors" \
    "${COMFY_DIR}/models/checkpoints/ltxv-13b-0.9.7-distilled.safetensors"
dl_if_missing "https://huggingface.co/comfyanonymous/flux_text_encoders/resolve/main/t5xxl_fp8_e4m3fn.safetensors" \
    "${COMFY_DIR}/models/text_encoders/t5xxl_fp8_e4m3fn.safetensors"

# Wan 2.2 I2V-14B Hero + UMT5 + Wan VAE
dl_if_missing "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/diffusion_models/wan2.2_i2v_14B_fp8_scaled.safetensors" \
    "${COMFY_DIR}/models/diffusion_models/wan2.2_i2v_14B_fp8_scaled.safetensors"
dl_if_missing "https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors" \
    "${COMFY_DIR}/models/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors"
dl_if_missing "https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/vae/wan_2.1_vae.safetensors" \
    "${COMFY_DIR}/models/vae/wan_2.1_vae.safetensors"

echo "==> 5/5 Starting Ollama, ComfyUI, Qwen3-TTS, and VeriFrame Studio..."
if ! command -v ollama >/dev/null 2>&1; then
    curl -fsSL https://ollama.com/install.sh | sh
fi
pgrep -x ollama >/dev/null || (nohup ollama serve >/tmp/ollama.log 2>&1 & sleep 3)
ollama pull qwen3.8:27b
ollama pull qwen3-vl:32b

pgrep -f "ComfyUI/main.py" >/dev/null || (
    nohup "${REPO_DIR}/.venv/bin/python" "${COMFY_DIR}/main.py" --listen 0.0.0.0 --port 8188 >/tmp/comfyui.log 2>&1 &
)
pgrep -f "tts_server.py" >/dev/null || (
    nohup "${REPO_DIR}/.venv/bin/python" "${REPO_DIR}/scripts/tts_server.py" >/tmp/tts.log 2>&1 &
)
pgrep -f "veriframe.ui:app" >/dev/null || (
    nohup "${REPO_DIR}/.venv/bin/python" -m uvicorn veriframe.ui:app --host 0.0.0.0 --port 8000 >/tmp/veriframe_ui.log 2>&1 &
)

sleep 3
echo ""
echo "===================================================="
echo " VeriFrame RunPod Studio is LIVE!"
echo "  - Studio Web UI : http://0.0.0.0:8000"
echo "  - ComfyUI API   : http://0.0.0.0:8188"
echo "  - Qwen3-TTS API : http://127.0.0.1:8020"
echo "  - Ollama API    : http://127.0.0.1:11434"
echo "===================================================="