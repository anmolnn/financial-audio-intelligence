from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
import os
import httpx
import uvicorn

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
    """Serve the UI so the whole app runs from http://localhost:8000"""
    return FileResponse(os.path.join(BASE_DIR, "index.html"))


@app.get("/health")
async def health():
    """Report whether Ollama is reachable and the configured model is present."""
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
            "models": models,
        }
    except Exception as e:
        return {
            "status": "error",
            "ollama_host": OLLAMA_HOST,
            "detail": f"{type(e).__name__}: {e}",
            "hint": "Start Ollama with: ollama serve",
        }


@app.post("/analyze")
async def analyze(request: TranscriptRequest):
    return await generate_financial_insights(request.text)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
