import asyncio
import json
import os
import re
from typing import Dict, Any, Optional, List
from datetime import datetime

import httpx

# ---------------------------------------------------------------------------
# Ollama configuration (local, no API key needed)
# ---------------------------------------------------------------------------
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2:3b")
REQUEST_TIMEOUT = float(os.environ.get("OLLAMA_TIMEOUT", "180"))

SYSTEM_PROMPT = """You are a Financial Intelligence Engine specialized in analyzing bank-customer call transcripts.
Analyze the transcript and return ONLY a valid JSON object matching the requested schema. No markdown, no code fences, no commentary.

RULES:
- CURRENCY: "dollar"/"$": "USD", "rupees"/"INR"/"Rs": "INR", else proper code or null.
- STRESS SCORE: Float between 1.0 and 10.0 (1.0 = very calm, 10.0 = extreme distress).
- STRESS LEVEL: Must be one of "low", "medium", or "high".
- SENTIMENT: Must be one of "positive", "neutral", or "negative".
- Use null for missing numerical/factual data and [] for empty lists.
- Extract exact words/phrases used by the customer for stress markers and evidence."""


class FinancialInsightsGenerator:
    """Financial Insights Generator backed by a local Ollama model."""

    def __init__(self, model: str = OLLAMA_MODEL, host: str = OLLAMA_HOST):
        self.model = model
        self.host = host.rstrip("/")

    # -- infrastructure -----------------------------------------------------

    async def initialize(self) -> None:
        """Verify Ollama is reachable and the model is pulled."""
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(f"{self.host}/api/tags")
            resp.raise_for_status()
            models = [m.get("name", "") for m in resp.json().get("models", [])]

        if not models:
            raise RuntimeError(
                f"Ollama at {self.host} has no models. Run: ollama pull {self.model}"
            )

        # Accept an exact match, or a match ignoring the ":latest" suffix.
        wanted = self.model.split(":")[0]
        if self.model not in models and not any(m.split(":")[0] == wanted for m in models):
            raise RuntimeError(
                f"Model '{self.model}' not found in Ollama. Available: {models}. "
                f"Run: ollama pull {self.model}"
            )
        print(f"[ollama] using model '{self.model}' at {self.host}")

    async def _chat(self, prompt: str) -> str:
        """Send one prompt to Ollama and return the raw assistant text."""
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            # Ask Ollama to constrain decoding to valid JSON.
            "format": "json",
            "options": {
                "temperature": 0.1,
                "num_ctx": 8192,
                "num_predict": 2048,
            },
        }

        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
            resp = await client.post(f"{self.host}/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()

        return (data.get("message", {}) or {}).get("content", "") or ""

    # -- main entry point ---------------------------------------------------

    async def generate_insights(
        self,
        transcript_text: str,
        call_metadata: Optional[Dict] = None,
    ) -> Dict[str, Any]:
        """Generate financial insights from a transcript."""

        if not transcript_text or not transcript_text.strip():
            return {
                "analysis_status": "failed",
                "failure_reason": "Empty transcript",
                "timestamp": datetime.now().isoformat(),
            }

        raw_content = ""

        BASE_PROMPT = f"""Analyze this bank call transcript and return ONLY the JSON object.

TRANSCRIPT:
\"\"\"{transcript_text.strip()}\>\"\"\"

SCHEMA:
{{
  "analysis_status": "success",
  "analysis_timestamp": "{datetime.now().isoformat()}",
  "conversation_metadata": {{
    "overall_confidence_score": 0.0 to 1.0,
    "language_detected": "en"
  }},
  "financial_speech_understanding": {{
    "customer_intents": {{
      "primary_intent": "payment_commitment | payment_dispute | hardship_disclosure | information_request | negotiation | complaint | callback_request | loan_inquiry",
      "confidence": 0.0 to 1.0,
      "secondary_intents": []
    }},
    "financial_entities": {{
      "currency_detected": "USD/INR or null",
      "amounts": [
        {{"value": 0.0, "label": "snake_case_name", "currency": "CODE", "context": "phrase from transcript"}}
      ],
      "dates": [],
      "account_numbers": [],
      "products": []
    }},
    "obligations_and_promises": {{
      "customer_commitments": [
        {{"type": "payment/callback/other", "description": "what was promised", "amount": null, "deadline": null, "confidence": 0.0}}
      ],
      "agent_commitments": []
    }}
  }},
  "emotion_and_stress_analysis": {{
    "overall_sentiment": "positive/neutral/negative",
    "stress_level": "low/medium/high",
    "stress_score": 1.0 to 10.0,
    "stress_markers_detected": ["exact words used"],
    "emotions_present": [],
    "cooperation_level": "cooperative/neutral/uncooperative",
    "escalation_risk": "low/medium/high"
  }},
  "risk_assessment": {{
    "financial_risk_level": "low/medium/high",
    "risk_indicators": [],
    "churn_risk": "low/medium/high",
    "hardship_indicators": []
  }},
  "actionable_financial_insights": {{
    "customer_need_summary": "One or two sentences summarizing what the customer needs.",
    "pain_points": [],
    "recommended_next_actions": [],
    "retention_actions": []
  }}
}}"""

        try:
            await self.initialize()

            raw_content = (await self._chat(BASE_PROMPT)).strip()
            if not raw_content:
                raise ValueError("Ollama returned an empty response")

            insights = json.loads(self._extract_json(raw_content))
            if not isinstance(insights, dict):
                raise ValueError("Model did not return a JSON object")

            insights = self._normalize(insights)

            if call_metadata:
                insights["call_metadata"] = call_metadata

            insights["model_used"] = self.model
            insights["overall_risk_score"] = self._calculate_risk_score(insights)

            return insights

        except (httpx.ConnectError, httpx.ConnectTimeout):
            return {
                "analysis_status": "failed",
                "failure_reason": (
                    f"Cannot reach Ollama at {self.host}. Start it with: ollama serve"
                ),
                "timestamp": datetime.now().isoformat(),
            }
        except (asyncio.TimeoutError, httpx.ReadTimeout):
            return {
                "analysis_status": "failed",
                "failure_reason": f"Ollama timed out after {REQUEST_TIMEOUT:.0f} seconds",
                "timestamp": datetime.now().isoformat(),
            }
        except json.JSONDecodeError as e:
            return {
                "analysis_status": "failed",
                "failure_reason": f"JSON parsing error: {e}",
                "raw_response": raw_content[:500],
                "timestamp": datetime.now().isoformat(),
            }
        except Exception as e:
            return {
                "analysis_status": "failed",
                "failure_reason": f"{type(e).__name__}: {e}",
                "timestamp": datetime.now().isoformat(),
            }

    # -- helpers ------------------------------------------------------------

    def _extract_json(self, raw_content: str) -> str:
        """Extract a JSON object from fenced or plain model output."""
        if "```json" in raw_content:
            match = re.search(r"```json\s*(\{.*?\})\s*```", raw_content, re.DOTALL)
            if match:
                return match.group(1)

        if "```" in raw_content:
            match = re.search(r"```\s*(\{.*?\})\s*```", raw_content, re.DOTALL)
            if match:
                return match.group(1)

        match = re.search(r"(\{.*\})", raw_content, re.DOTALL)
        if match:
            return match.group(1)

        return raw_content

    def _normalize(self, insights: Dict[str, Any]) -> Dict[str, Any]:
        """Guarantee the keys the frontend reads exist, so the UI never breaks."""

        insights.setdefault("analysis_status", "success")
        insights.setdefault("analysis_timestamp", datetime.now().isoformat())

        emotion = insights.get("emotion_and_stress_analysis")
        if not isinstance(emotion, dict):
            emotion = {}
        emotion.setdefault("overall_sentiment", "neutral")
        emotion.setdefault("stress_level", "unknown")
        emotion.setdefault("stress_score", 0.0)
        emotion.setdefault("stress_markers_detected", [])
        emotion.setdefault("emotions_present", [])

        # Small models sometimes emit the score as a string or on a 0-100 scale.
        try:
            score = float(emotion["stress_score"])
        except (TypeError, ValueError):
            score = 0.0
        if score > 10:
            score = score / 10.0
        emotion["stress_score"] = round(max(0.0, min(score, 10.0)), 1)

        if not isinstance(emotion["stress_markers_detected"], list):
            emotion["stress_markers_detected"] = [str(emotion["stress_markers_detected"])]
        emotion["stress_markers_detected"] = [
            str(m) for m in emotion["stress_markers_detected"] if m
        ]
        insights["emotion_and_stress_analysis"] = emotion

        actionable = insights.get("actionable_financial_insights")
        if not isinstance(actionable, dict):
            actionable = {}
        actionable.setdefault("customer_need_summary", "No summary produced.")
        actionable.setdefault("pain_points", [])
        actionable.setdefault("recommended_next_actions", [])
        actionable.setdefault("retention_actions", [])
        if not isinstance(actionable["recommended_next_actions"], list):
            actionable["recommended_next_actions"] = [
                str(actionable["recommended_next_actions"])
            ]
        actionable["recommended_next_actions"] = [
            str(a) for a in actionable["recommended_next_actions"] if a
        ]
        insights["actionable_financial_insights"] = actionable

        risk = insights.get("risk_assessment")
        if not isinstance(risk, dict):
            risk = {}
        risk.setdefault("financial_risk_level", "low")
        risk.setdefault("churn_risk", "low")
        risk.setdefault("risk_indicators", [])
        risk.setdefault("hardship_indicators", [])
        insights["risk_assessment"] = risk

        fsu = insights.get("financial_speech_understanding")
        if not isinstance(fsu, dict):
            fsu = {}
        intents = fsu.get("customer_intents")
        if not isinstance(intents, dict):
            intents = {}
        intents.setdefault("primary_intent", "unknown")
        intents.setdefault("confidence", 0.0)
        intents.setdefault("secondary_intents", [])
        fsu["customer_intents"] = intents
        fsu.setdefault("financial_entities", {})
        fsu.setdefault("obligations_and_promises", {})
        insights["financial_speech_understanding"] = fsu

        return insights

    def _calculate_risk_score(self, insights: Dict) -> float:
        """Calculate an overall risk score (0-100)."""
        score = 0.0

        try:
            stress_score = insights["emotion_and_stress_analysis"].get("stress_score", 0.0)
            score += (float(stress_score) / 10.0) * 30

            risk_map = {"low": 5, "medium": 15, "high": 25}

            financial_risk = insights["risk_assessment"].get("financial_risk_level", "low")
            score += risk_map.get(str(financial_risk).lower(), 5)

            churn_risk = insights["risk_assessment"].get("churn_risk", "low")
            score += risk_map.get(str(churn_risk).lower(), 5)

            sentiment = insights["emotion_and_stress_analysis"].get(
                "overall_sentiment", "neutral"
            )
            if str(sentiment).lower() == "negative":
                score += 15
            elif str(sentiment).lower() == "neutral":
                score += 5

        except Exception:
            return 50.0

        return round(min(score, 100.0), 1)

    async def batch_analyze(
        self, transcripts: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Analyze multiple transcripts sequentially."""
        results = []
        for idx, item in enumerate(transcripts, 1):
            print(f"Analyzing transcript {idx}/{len(transcripts)}...")
            results.append(
                await self.generate_insights(
                    transcript_text=item.get("transcript", ""),
                    call_metadata=item.get("metadata"),
                )
            )
        return results


# ---------------------------------------------------------------------------
# Module-level API consumed by app.py
# ---------------------------------------------------------------------------

_generator = FinancialInsightsGenerator()


async def generate_financial_insights(
    text: str,
    call_metadata: Optional[Dict] = None,
) -> Dict[str, Any]:
    """Analyze a transcript and return the insights dict. Used by the FastAPI route."""
    return await _generator.generate_insights(
        transcript_text=text,
        call_metadata=call_metadata,
    )


# ---------------------------------------------------------------------------
# CLI demo
# ---------------------------------------------------------------------------

SAMPLE_TRANSCRIPT = """
I wanted to talk about my account because the credit card bill I received this month is much higher than usual and I'm really confused about how the interest has been calculated, I've been paying on time mostly but this sudden jump doesn't make sense to me and it's putting pressure on my monthly budget, paying the entire outstanding amount right now is difficult so I wanted to check if there is any option to convert the balance into EMIs and what the interest rate and processing charges would look like for that, I also need clarity because last time when I spoke to someone they said the charges would be minimal but I don't see that reflected here, apart from this I had applied for a personal loan through the mobile app almost three weeks ago and there has been no update since then which is honestly frustrating because I was counting on that amount for some urgent expenses, I've already uploaded all the documents and completed the KYC so I don't understand what the delay is, this kind of experience makes me feel like my concerns are not being taken seriously and if this continues I may have to consider moving my banking relationship elsewhere even though I've been a customer for a long time, I understand your concern and I apologize for the inconvenience caused, I will check the details of your credit card account and explain how the interest has been calculated and whether any late payment or revolving balance has impacted it, regarding the EMI conversion there is a facility available subject to eligibility and I will clearly explain the applicable interest rate and processing fee before proceeding so there are no surprises, about the personal loan application I can see that it is currently under verification and I agree that the delay is longer than expected, I will raise a service request right away and ensure that someone from the loan processing team contacts you within the next 24 hours with a clear update on the status, please be assured that we value your relationship and I will make sure your concerns are addressed properly, that's fine but I really want clear answers this time because I've already followed up multiple times and repeating the same thing again is tiring, I just want transparency on the structured charges and a definite timeline on the loan, absolutely I understand and I will summarize everything before we end the conversation so you have complete clarity on the next steps and timelines.
"""


async def main():
    print("=" * 80)
    print("FINANCIAL INSIGHTS GENERATOR - Ollama Edition")
    print("=" * 80)

    generator = FinancialInsightsGenerator()

    print("\nAnalyzing transcript...\n")
    result = await generator.generate_insights(
        transcript_text=SAMPLE_TRANSCRIPT,
        call_metadata={"call_id": "DEMO_001", "date": "2024-02-09", "channel": "phone"},
    )

    print("=" * 80)
    print("ANALYSIS RESULTS")
    print("=" * 80)
    print(json.dumps(result, indent=2))

    with open("financial_insights_result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print("\n" + "=" * 80)
    print("Analysis complete. Results saved to financial_insights_result.json")
    print("=" * 80)

    if result.get("analysis_status") == "success":
        print("\nKEY METRICS:")
        print(f"  Overall Risk Score: {result.get('overall_risk_score', 0):.1f}/100")

        intent = result["financial_speech_understanding"]["customer_intents"]
        print(f"  Primary Intent: {intent.get('primary_intent', 'N/A')}")

        stress = result["emotion_and_stress_analysis"]
        print(
            f"  Stress Level: {stress.get('stress_level', 'N/A')} "
            f"({stress.get('stress_score', 0):.1f}/10)"
        )
        print(f"  Churn Risk: {result['risk_assessment'].get('churn_risk', 'N/A')}")
    else:
        print(f"\nFAILED: {result.get('failure_reason')}")


if __name__ == "__main__":
    asyncio.run(main())
