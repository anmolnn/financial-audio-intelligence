import os
import uvicorn
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
import httpx
import tempfile
import speech_recognition as sr
from pydub import AudioSegment
from trial import generate_financial_insights, OLLAMA_HOST, OLLAMA_MODEL

app = FastAPI(title="Financial Audio Intelligence")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

class TranscriptRequest(BaseModel):
    text: str

@app.get("/")
async def index():
    return FileResponse(os.path.join(BASE_DIR, "index.html"))

@app.get("/health")
async def health():
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(f"{OLLAMA_HOST}/api/tags")
            resp.raise_for_status()
            models = [m.get("name", "") for m in resp.json().get("models", [])]
        return {
            "status": "ok",
            "ollama_host": OLLAMA_HOST,
            "model": OLLAMA_MODEL,
            "model_available": OLLAMA_MODEL in models,
        }
    except Exception as e:
        return {"status": "error", "detail": str(e)}

@app.post("/analyze")
async def analyze(request: TranscriptRequest):
    return await generate_financial_insights(request.text)

@app.post("/transcribe")
async def transcribe_audio(file: UploadFile = File(...)):
    """Convert audio file to text."""
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            # Convert audio to wav format for speech_recognition
            audio = AudioSegment.from_file(file.file)
            audio.export(tmp.name, format="wav")
            tmp_path = tmp.name

        recognizer = sr.Recognizer()
        with sr.AudioFile(tmp_path) as source:
            audio_data = recognizer.record(source)
            text = recognizer.recognize_google(audio_data)

        os.remove(tmp_path)
        return {"text": text}
    except Exception as e:
        if 'tmp_path' in locals() and os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
