"""
Agent 6 – Temporal Consistency Agent.

Checks that model outputs prioritize the most recent information.
Tracks token usage and cost for each evaluation call.
"""
from __future__ import annotations

import json
import re
import time
from datetime import datetime

from benchmark.config import COST_PER_1K_TOKENS
from benchmark.utils.logger import get_logger

logger = get_logger(__name__)

_JUDGE_MODEL = "gpt-4.1-mini"
_SYSTEM = "You are a temporal accuracy expert. Respond ONLY with valid JSON."

_PROMPT = """
Evaluate the temporal consistency of this model output.

Retrieved Articles (with publication dates):
{sources}

Model Output:
{output}

Current Date: {today}

Tasks:
1. Check whether the model correctly prioritized the most recent articles
2. Identify any references to outdated information when newer exists
3. Penalize if recent (2025-2026) context is missing
4. Award freshness_score: 0 (only old info) to 10 (correctly uses latest)

Respond with this exact JSON (no markdown):
{{
  "freshness_score": 0,
  "issues": [],
  "verdict": "",
  "most_recent_date_used": "",
  "oldest_date_referenced": ""
}}
"""


class TemporalConsistencyAgent:
    def __init__(self) -> None:
        self._model = None
        try:
            from benchmark.models.openai_model import OpenAIModel
            self._model = OpenAIModel(_JUDGE_MODEL)
        except Exception as exc:
            logger.warning("TemporalConsistencyAgent: model unavailable (%s)", exc)

    def check(self, model_output: dict, source_articles: list[dict]) -> dict:
        if model_output.get("error"):
            return {
                "freshness_score": 0, "issues": ["Model returned error"], "verdict": "N/A",
                "most_recent_date_used": "", "oldest_date_referenced": "",
                "evaluator_cost_usd": 0.0, "evaluator_tokens": 0, "evaluator_latency_ms": 0.0,
            }

        if self._model:
            result = self._llm_check(model_output, source_articles)
            if result:
                return result

        return self._rule_based_check(model_output, source_articles)

    def _llm_check(self, model_output: dict, source_articles: list[dict]) -> dict | None:
        try:
            sources_text = "\n".join(
                f"[{i+1}] {a.get('title', '')} — {a.get('published_date', 'unknown date')}"
                for i, a in enumerate(source_articles)
            )
            output_text = json.dumps(model_output, ensure_ascii=False)[:1500]
            today = datetime.utcnow().strftime("%Y-%m-%d")
            prompt = _PROMPT.format(sources=sources_text, output=output_text, today=today)

            t0 = time.perf_counter()
            resp = self._model.generate(prompt, system=_SYSTEM)
            latency_ms = (time.perf_counter() - t0) * 1000

            if resp["error"]:
                return None

            tokens = resp["tokens"].get("total", 0)
            rate = COST_PER_1K_TOKENS.get(_JUDGE_MODEL, 0.00025)
            cost = (tokens / 1000) * rate

            from benchmark.utils.json_parser import extract_json
            data = extract_json(resp["content"], caller="TemporalConsistencyAgent")
            if data is None:
                return None
            data["evaluator_cost_usd"] = round(cost, 5)
            data["evaluator_tokens"] = tokens
            data["evaluator_latency_ms"] = round(latency_ms, 1)
            return data
        except Exception as exc:
            logger.warning("TemporalConsistencyAgent LLM error: %s", exc)
            return None

    def _rule_based_check(self, model_output: dict, source_articles: list[dict]) -> dict:
        synthesis = model_output.get("final_synthesis", "")
        years = re.findall(r"\b(20\d{2})\b", synthesis)
        current_year = datetime.utcnow().year

        recent_refs = sum(1 for y in years if int(y) >= current_year - 1)
        score = min(10, 5 + recent_refs * 2) if years else 5
        verdict = (
            "Uses recent data" if score >= 7
            else ("Mixed temporal coverage" if score >= 4 else "Relies on outdated data")
        )
        return {
            "freshness_score": score,
            "issues": [] if score >= 7 else ["Limited references to recent dates"],
            "verdict": verdict,
            "most_recent_date_used": str(max(years, key=int)) if years else "",
            "oldest_date_referenced": str(min(years, key=int)) if years else "",
            "evaluator_cost_usd": 0.0,
            "evaluator_tokens": 0,
            "evaluator_latency_ms": 0.0,
        }
