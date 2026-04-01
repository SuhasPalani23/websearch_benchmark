"""
Agent 4 – Reasoning Trace Auditor.

Evaluates whether a model's output is grounded in the source documents.
Tracks token usage and cost for each evaluation call.
"""
from __future__ import annotations

import json
import re
import time

from benchmark.config import COST_PER_1K_TOKENS
from benchmark.utils.logger import get_logger

logger = get_logger(__name__)

_JUDGE_MODEL = "gpt-4.1-mini"
_SYSTEM = "You are a reasoning fidelity auditor. Respond ONLY with valid JSON."

_PROMPT = """
Evaluate the following model output for reasoning fidelity.

Source Articles:
{sources}

Model Output:
{output}

Tasks:
1. Check whether claims in the output are supported by the sources
2. Identify unsupported claims or citations to non-existent sources
3. Check for prior knowledge injection (claims not derivable from sources)
4. Score reasoning fidelity: 0 (completely hallucinated) to 10 (fully grounded)
5. Classify: "grounded" | "partially grounded" | "hallucinated"

Respond with this exact JSON (no markdown):
{{
  "fidelity_score": 0,
  "issues": ["list of specific unsupported claims or problems"],
  "verdict": "grounded",
  "supported_claims": 0,
  "total_claims": 0
}}
"""


class ReasoningTraceAgent:
    def __init__(self) -> None:
        self._model = None
        try:
            from benchmark.models.openai_model import OpenAIModel
            self._model = OpenAIModel(_JUDGE_MODEL)
        except Exception as exc:
            logger.warning("ReasoningTraceAgent: model unavailable (%s)", exc)

    def evaluate(self, model_output: dict, source_articles: list[dict]) -> dict:
        if model_output.get("error"):
            return {
                "fidelity_score": 0, "issues": ["Model returned error"],
                "verdict": "hallucinated", "supported_claims": 0, "total_claims": 0,
                "evaluator_cost_usd": 0.0, "evaluator_tokens": 0, "evaluator_latency_ms": 0.0,
            }

        if self._model:
            result = self._llm_evaluate(model_output, source_articles)
            if result:
                return result

        return self._rule_based_evaluate(model_output, source_articles)

    def _llm_evaluate(self, model_output: dict, source_articles: list[dict]) -> dict | None:
        try:
            sources_text = "\n\n".join(
                f"[{i+1}] {a.get('title','')}: {a.get('snippet','')[:400]}"
                for i, a in enumerate(source_articles)
            )
            output_text = json.dumps(model_output, ensure_ascii=False)[:2000]
            prompt = _PROMPT.format(sources=sources_text, output=output_text)

            t0 = time.perf_counter()
            resp = self._model.generate(prompt, system=_SYSTEM)
            latency_ms = (time.perf_counter() - t0) * 1000

            if resp["error"]:
                return None

            tokens = resp["tokens"].get("total", 0)
            rate = COST_PER_1K_TOKENS.get(_JUDGE_MODEL, 0.003)
            cost = (tokens / 1000) * rate

            from benchmark.utils.json_parser import extract_json
            data = extract_json(resp["content"], caller="ReasoningTraceAgent")
            if data is None:
                return None
            data["evaluator_cost_usd"] = round(cost, 5)
            data["evaluator_tokens"] = tokens
            data["evaluator_latency_ms"] = round(latency_ms, 1)
            return data
        except Exception as exc:
            logger.warning("ReasoningTraceAgent LLM error: %s", exc)
            return None

    def _rule_based_evaluate(self, model_output: dict, source_articles: list[dict]) -> dict:
        synthesis = model_output.get("final_synthesis", "")
        citations_found = len(re.findall(r"\[\d+\]", synthesis))
        total_sources = len(source_articles)
        score = min(10, int((citations_found / max(total_sources, 1)) * 10))
        verdict = "grounded" if score >= 7 else ("partially grounded" if score >= 4 else "hallucinated")
        return {
            "fidelity_score": score,
            "issues": [] if score >= 7 else ["Insufficient source citations in synthesis"],
            "verdict": verdict,
            "supported_claims": citations_found,
            "total_claims": total_sources,
            "evaluator_cost_usd": 0.0,
            "evaluator_tokens": 0,
            "evaluator_latency_ms": 0.0,
        }
