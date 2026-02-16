import os
import uuid
from pathlib import Path

import torch
import soundfile as sf
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from qwen_tts import Qwen3TTSModel

app = FastAPI(title="Voice Clone TTS")

# CORS for local dev
app.add_middleware(
      CORSMiddleware,
      allow_origins=["*"],
      allow_methods=["*"],
      allow_headers=["*"],
)

# ---------- Model loading (once at startup) ----------
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
ATTN = "flash_attention_2" if torch.cuda.is_available() else "eager"

print("Loading Qwen3-TTS-12Hz-1.7B-Base model...")
model = Qwen3TTSModel.from_pretrained(
      "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
      device=DEVICE,
      attn_implementation=ATTN,
)
print("Model loaded!")

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

SUPPORTED_LANGUAGES = [
      "Auto", "Chinese", "English", "Japanese", "Korean",
      "German", "French", "Russian", "Portuguese", "Spanish", "Italian",
]


@app.get("/api/languages")
def get_languages():
      return {"languages": SUPPORTED_LANGUAGES}


@app.post("/api/clone")
async def clone_voice(
      ref_audio: UploadFile = File(...),
      ref_text: str = Form(""),
      target_text: str = Form(...),
      language: str = Form("Auto"),
):
      """Clone a voice from reference audio and synthesize target_text."""
      if language not in SUPPORTED_LANGUAGES:
                raise HTTPException(400, f"Unsupported language: {language}")

      if not target_text.strip():
                raise HTTPException(400, "target_text is required")

      # Save uploaded reference audio
      suffix = Path(ref_audio.filename or "audio.wav").suffix or ".wav"
      ref_path = UPLOAD_DIR / f"{uuid.uuid4()}{suffix}"
      with open(ref_path, "wb") as f:
                f.write(await ref_audio.read())

      # Generate cloned speech
      out_id = uuid.uuid4()
      out_path = OUTPUT_DIR / f"{out_id}.wav"

    try:
              wavs = model.generate_voice_clone(
                            text=target_text,
                            language=language,
                            ref_audio=str(ref_path),
                            ref_text=ref_text if ref_text.strip() else None,
                            output_path=str(out_path),
              )
except Exception as e:
          raise HTTPException(500, f"Generation failed: {e}")
finally:
          ref_path.unlink(missing_ok=True)

    return FileResponse(
              str(out_path),
              media_type="audio/wav",
              filename=f"cloned_{out_id}.wav",
    )


# Serve frontend
FRONTEND_DIR = Path(__file__).parent.parent / "frontend"
if FRONTEND_DIR.exists():
      app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
