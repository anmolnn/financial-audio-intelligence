# Financial Audio Intelligence

Analyzes financial call transcripts with a **local LLM** via [Ollama](https://ollama.com) — no API keys, no cloud calls, nothing leaves your machine.

Paste a customer service transcript and get back structured JSON: detected intent, financial entities (amounts, dates, products, account numbers), commitments made by both sides, a stress score, risk assessment, and recommended next actions.

## Screenshot

The UI shows a live stress monitor and a strategic summary alongside the raw transcript input.

## Requirements

- Python 3.9+
- [Ollama](https://ollama.com/download) installed and running
- A pulled model (default `llama3.2:3b`)

## Setup

```bash
pip install -r requirements.txt
ollama pull llama3.2:3b
```

## Run

```bash
python app.py
```

Open <http://localhost:8000>. The FastAPI server serves the UI and the API on the same port.

To analyze the bundled sample transcript from the command line instead:

```bash
python trial.py
```

## Configuration

All optional, read from the environment:

| Variable | Default | Purpose |
| --- | --- | --- |
| `OLLAMA_HOST` | `http://localhost:11434` | Where Ollama is listening |
| `OLLAMA_MODEL` | `llama3.2:3b` | Model used for analysis |
| `OLLAMA_TIMEOUT` | `180` | Seconds before a request is abandoned |

A larger model gives noticeably better schema adherence. On an 8 GB GPU:

```bash
ollama pull qwen2.5:7b
OLLAMA_MODEL=qwen2.5:7b python app.py
```

## API

### `GET /`
Serves the web UI.

### `GET /health`
Reports whether Ollama is reachable and whether the configured model is pulled.

```json
{ "status": "ok", "model": "llama3.2:3b", "model_available": true }
```

### `POST /analyze`
```json
{ "text": "transcript text here" }
```

Returns the insights object. On failure it returns `{"analysis_status": "failed", "failure_reason": "..."}` rather than raising, so the UI can always render something.

## Output shape

```json
{
  "analysis_status": "success",
  "financial_speech_understanding": {
    "customer_intents": { "primary_intent": "payment_dispute", "confidence": 0.9 },
    "financial_entities": { "currency_detected": "INR", "amounts": [], "products": [] },
    "obligations_and_promises": { "customer_commitments": [], "agent_commitments": [] }
  },
  "emotion_and_stress_analysis": {
    "overall_sentiment": "negative",
    "stress_level": "high",
    "stress_score": 8.0,
    "stress_markers_detected": ["desperate", "can't handle"]
  },
  "risk_assessment": { "financial_risk_level": "high", "churn_risk": "high" },
  "actionable_financial_insights": {
    "customer_need_summary": "...",
    "recommended_next_actions": []
  },
  "overall_risk_score": 89.0
}
```

`overall_risk_score` is computed locally in `_calculate_risk_score()` from the stress score, financial risk, churn risk and sentiment — not by the model.

## Notes

Small models drift on output shape, so `_normalize()` guarantees every field the frontend reads exists and clamps the stress score to 0–10. The prompt schema deliberately uses `<type descriptor>` placeholders rather than realistic example values — 3B models copy concrete examples verbatim instead of analyzing the transcript.

First request after Ollama starts is slow while the model loads into VRAM; subsequent analyses take a few seconds.

## Files

| File | Purpose |
| --- | --- |
| `app.py` | FastAPI server — serves UI, `/health`, `/analyze` |
| `trial.py` | Prompt, Ollama client, normalization, risk scoring, CLI demo |
| `index.html` | Single-page UI (Tailwind via CDN) |
