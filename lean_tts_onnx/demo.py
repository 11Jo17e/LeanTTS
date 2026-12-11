"""Local browser demo that streams PCM from LeanTTS."""
import argparse
import asyncio
from base64 import b64encode
from io import BytesIO
import json
import logging
from pathlib import Path
from time import perf_counter

from .runtime import LeanTTS

MAX_UPLOAD_BYTES = 32 * 1024 * 1024


def create_demo(model, transcribe=None):
    import numpy as np
    from fastapi import FastAPI, File, Form, HTTPException, UploadFile
    from fastapi.responses import HTMLResponse, StreamingResponse
    from starlette.concurrency import run_in_threadpool

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    html = Path(__file__).with_name("demo.html").read_text(encoding="utf-8")
    html = html.replace('data-whisper="false"', f'data-whisper="{str(transcribe is not None).lower()}"')
    inference_lock = asyncio.Lock()

    @app.get("/", response_class=HTMLResponse)
    async def index():
        return html

    async def read_reference(reference_audio):
        try:
            audio = await reference_audio.read(MAX_UPLOAD_BYTES + 1)
        finally:
            await reference_audio.close()
        if not audio:
            raise HTTPException(422, "Choose a reference recording.")
        if len(audio) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "Choose a reference recording smaller than 32 MiB.")
        return audio

    @app.post("/transcribe")
    async def transcribe_reference(reference_audio: UploadFile = File(...)):
        if transcribe is None:
            raise HTTPException(404, "Whisper is unavailable. Enter the transcript manually.")
        audio = await read_reference(reference_audio)
        try:
            async with inference_lock:
                text = await run_in_threadpool(transcribe, audio)
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        if not text:
            raise HTTPException(422, "No speech was recognized. Enter the transcript manually.")
        return {"text": text}

    @app.post("/synthesize")
    async def synthesize(
        reference_audio: UploadFile = File(...),
        reference_text: str = Form(...),
        target_text: str = Form(...),
        seconds: float | None = Form(None),
    ):
        if not reference_text.strip() or not target_text.strip():
            raise HTTPException(422, "Enter both the reference transcript and the text to synthesize.")
        audio = await read_reference(reference_audio)

        async def stream():
            async with inference_lock:
                chunks = model.stream(BytesIO(audio), reference_text, target_text, seconds=seconds)
                try:
                    while (pcm := await run_in_threadpool(next, chunks, None)) is not None:
                        if not np.isfinite(pcm).all():
                            raise RuntimeError("The model returned invalid audio.")
                        pcm = np.round(np.clip(pcm, -1.0, 32767 / 32768) * 32768).astype("<i2")
                        yield json.dumps({"pcm": b64encode(pcm.tobytes()).decode("ascii")}) + "\n"
                    yield '{"done":true}\n'
                except ValueError as error:
                    yield json.dumps({"error": str(error)}) + "\n"
                except Exception:
                    logging.getLogger(__name__).exception("LeanTTS demo synthesis failed")
                    yield '{"error":"Synthesis failed. Check that the reference is a supported audio file."}\n'
                finally:
                    chunks.close()

        return StreamingResponse(
            stream(),
            media_type="application/x-ndjson",
            headers={
                "Cache-Control": "no-store",
                "X-Accel-Buffering": "no",
                "X-Sample-Rate": str(model.sample_rate),
            },
        )

    return app


def warm_up(model):
    import jieba
    import numpy as np
    import soundfile as sf

    jieba.initialize()

    # A synthetic clip exercises the reference encoder without bundling voice data.
    rate = model.sample_rate
    times = np.arange(2 * rate, dtype=np.float32) / rate
    reference = 0.08 * np.sin(2 * np.pi * 220 * times)
    wav = BytesIO()
    sf.write(wav, reference, rate, format="WAV")
    wav.seek(0)
    for _ in model.stream(wav, "A short reference.", "This is a warm-up.", seconds=1.6):
        pass


def main():
    parser = argparse.ArgumentParser(prog="lean-tts-demo")
    parser.add_argument("--model", required=True, type=Path, help="Path to a complete model bundle")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--whisper-model", type=Path, help="Optional local Whisper model directory")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    try:
        import fastapi
        import python_multipart
        import uvicorn
    except ImportError as error:
        parser.exit(1, f"Install the demo extra with python -m pip install '.[demo]' ({error}).\n")
    model = LeanTTS(args.model, threads=args.threads)
    print("Preparing LeanTTS for the first request...", flush=True)
    started = perf_counter()
    warm_up(model)
    print(f"Warm-up finished in {perf_counter() - started:.2f} s.", flush=True)
    transcribe = None
    if args.whisper_model is not None:
        from .whisper import WhisperTranscriber

        try:
            transcribe = WhisperTranscriber(args.whisper_model, threads=min(args.threads, 2))
        except ImportError as error:
            parser.exit(1, f"Install the Whisper extra with python -m pip install '.[demo,asr]' ({error}).\n")
    uvicorn.run(create_demo(model, transcribe), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
