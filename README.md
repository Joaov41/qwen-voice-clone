# VoiceClone - AI Voice Cloning with Qwen3-TTS

Clone any voice in seconds. Record or upload a short audio sample, and the AI will generate new speech in that voice. Supports 10 languages.

## Features

- **Voice Cloning**: Upload or record a reference audio, and generate speech in that voice
- **10 Languages**: Chinese, English, Japanese, Korean, German, French, Russian, Portuguese, Spanish, Italian
- **Browser Recording**: Record reference audio directly from the browser
- **Dark UI**: Modern dark theme

## Requirements

- Python 3.10+
- NVIDIA GPU with 6-8GB+ VRAM (for the 1.7B model)
- CUDA toolkit

## Quick Start

### 1. Create environment

```bash
conda create -n voiceclone python=3.12 -y
conda activate voiceclone
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
# Optional: FlashAttention 2 for better performance
pip install -U flash-attn --no-build-isolation
```

### 3. Run the server

```bash
cd backend
uvicorn main:app --host 0.0.0.0 --port 8000
```

### 4. Open the app

Open your browser to http://localhost:8000

## How It Works

1. **Provide a voice sample** - Record audio or upload a WAV/MP3/WEBM file
2. **Enter reference text** (optional) - Transcription of the reference audio improves quality
3. **Enter target text** - The text you want spoken in the cloned voice
4. **Generate** - Click Clone Voice and download the result

## Model

Uses [Qwen3-TTS-12Hz-1.7B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) for voice cloning. The model is automatically downloaded on first run.

For a lighter version, switch to the 0.6B variant by changing the model name in `backend/main.py`.

## License

Apache 2.0 (same as the Qwen3-TTS model)
