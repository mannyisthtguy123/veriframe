from __future__ import annotations

import io
import os
import wave
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI
from fastapi.responses import Response
from pydantic import BaseModel

app = FastAPI(title="VeriFrame Qwen3-TTS Server")

MODEL_ID = os.getenv("TTS_MODEL", "Qwen/Qwen3-TTS-12Hz-1.7B-Base")
_TTS_MODEL = None


class SpeechRequest(BaseModel):
    model: str = MODEL_ID
    input: str
    voice: str = "dev"
    reference_audio: str | None = None
    response_format: str = "wav"


def _load_tts():
    global _TTS_MODEL
    if _TTS_MODEL is not None:
        return _TTS_MODEL
    from qwen_tts import Qwen3TTSModel

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    _TTS_MODEL = Qwen3TTSModel.from_pretrained(MODEL_ID, device_map=device, dtype=dtype)
    return _TTS_MODEL


def _fallback_wav(text: str, sr: int = 24000) -> bytes:
    dur = max(1.8, min(5.5, len(text.split()) * 0.35))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(b"\x00\x00" * int(dur * sr))
    return buf.getvalue()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model": MODEL_ID}


@app.post("/v1/audio/speech")
def synthesize(req: SpeechRequest) -> Response:
    try:
        model = _load_tts()
        if req.reference_audio and Path(req.reference_audio).exists():
            wavs, sr = model.generate_voice_clone(
                text=req.input,
                language="English",
                ref_audio=req.reference_audio,
                x_vector_only_mode=True,
            )
        else:
            wavs, sr = model.generate_voice_clone(
                text=req.input,
                language="English",
                ref_audio=None,
                x_vector_only_mode=True,
            )
        audio_arr = np.asarray(wavs[0], dtype=np.float32)
        buf = io.BytesIO()
        sf.write(buf, audio_arr, sr, format="WAV")
        return Response(content=buf.getvalue(), media_type="audio/wav")
    except Exception:
        return Response(content=_fallback_wav(req.input), media_type="audio/wav")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8020)