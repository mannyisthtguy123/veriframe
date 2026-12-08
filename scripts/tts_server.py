from __future__ import annotations

import asyncio
import io
import os
import tempfile
import traceback
from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import Response
from pydantic import BaseModel

app = FastAPI(title="VeriFrame Multi-Voice TTS Server")

MODEL_ID = os.getenv("TTS_MODEL", "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice")
_TTS_MODEL = None
_TTS_FAILED = False


class SpeechRequest(BaseModel):
    instruct: str = ""
    model: str = MODEL_ID
    input: str
    voice: str = "dev"
    reference_audio: str | None = None
    response_format: str = "wav"


def _load_tts():
    global _TTS_MODEL, _TTS_FAILED
    if _TTS_FAILED:
        return None
    if _TTS_MODEL is not None:
        return _TTS_MODEL
    try:
        import torch
        from qwen_tts import Qwen3TTSModel

        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        _TTS_MODEL = Qwen3TTSModel.from_pretrained(MODEL_ID, device_map=device, dtype=dtype)
        return _TTS_MODEL
    except Exception:
        traceback.print_exc()
        _TTS_FAILED = True
        return None


def _select_voices(voice_id: str) -> tuple[str, str]:
    v = voice_id.lower().strip()
    if v in ("ai_core", "vance"):
        return "Aiden", "en-US-ChristopherNeural"
    if v in ("silas", "barkeep"):
        return "Eric", "en-US-GuyNeural"
    if v in ("mara", "witness"):
        return "Serena", "en-US-AriaNeural"
    return "Ryan", "en-US-AndrewNeural"


async def _edge_tts_wav(text: str, voice_id: str) -> bytes:
    import edge_tts
    _, edge_voice = _select_voices(voice_id)
    with tempfile.TemporaryDirectory() as tmpdir:
        mp3_path = Path(tmpdir) / "line.mp3"
        wav_path = Path(tmpdir) / "line.wav"
        comm = edge_tts.Communicate(text, edge_voice)
        await comm.save(str(mp3_path))
        proc = await asyncio.create_subprocess_exec(
            "ffmpeg", "-y", "-loglevel", "error", "-i", str(mp3_path), "-ar", "24000", "-ac", "1", str(wav_path)
        )
        await proc.wait()
        return wav_path.read_bytes()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model": MODEL_ID}


@app.post("/v1/audio/speech")
async def synthesize(req: SpeechRequest) -> Response:
    model = _load_tts()
    if model is not None:
        try:
            import numpy as np
            import soundfile as sf

            qwen_speaker, _ = _select_voices(req.voice)
            wavs, sr = model.generate_custom_voice(
                text=req.input,
                language="English",
                speaker=qwen_speaker,
                instruct=req.instruct,
            )
            audio_arr = np.asarray(wavs[0], dtype=np.float32)
            buf = io.BytesIO()
            sf.write(buf, audio_arr, sr, format="WAV")
            return Response(content=buf.getvalue(), media_type="audio/wav")
        except Exception:
            traceback.print_exc()

    from fastapi import HTTPException
    raise HTTPException(
        status_code=503,
        detail="Qwen voice generation failed. Check /tmp/tts.log; no fallback voice was substituted."
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8020)
