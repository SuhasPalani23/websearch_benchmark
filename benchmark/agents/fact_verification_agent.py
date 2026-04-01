"""
Agent 5 – Fact Verification + Aspect Coverage Agent.

Checks:
  1. How many expected_aspects the model's answer covered (aspect_coverage_score)
  2. Whether cited claims are accurate vs source snippets (accuracy_score)

Tracks its own evaluation cost.
"""
from __future__ import annotations

import json
import re
import time

from benchmark.config import COST_PER_1K_TOKENS
from benchmark.utils.logger import get_logger

logger = get_logger(__name__)

_JUDGE_MODEL = "gpt-4.1-mini"
_SYSTEM = "You are a fact-checking and rubric-grading expert. Respond ONLY with valid JSON."

_PROMPT = """
Grade the following answer against the evaluation rubric.

QUESTION:
{question}

EXPECTED ASPECTS (rubric – each aspect the answer should cover):
{aspects}

MODEL ANSWER:
{answer}

SOURCE ARTICLES:
{sources}

Tasks:
1. For each expected aspect, determine if the answer meaningfully covers it (yes/partial/no).
2. Identify any hallucinated claims (not supported by sources).
3. Identify misinterpretations of source material.
4. Compute aspect_coverage_score = (fully_covered + 0.5 * partially_covered) / total_aspects * 10
5. Compute accuracy_score = (verified_claims / total_claims) * 10

Respond with this exact JSON (no markdown):
{{
  "aspect_coverage": [
    {{"aspect": "aspect text", "covered": "yes|partial|no", "evidence": "quote or reason"}}
  ],
  "aspect_coverage_score": 0.0,
  "accuracy_score": 0.0,
  "hallucinations": ["specific hallucinated claim"],
  "misinterpretations": ["specific misinterpretation"],
  "total_claims_checked": 0
}}
"""


class FactVerificationAgent:
    def __init__(self) -> None:
        self._model = None
        try:
            from benchmark.models.openai_model import OpenAIModel
            self._model = OpenAIModel(_JUDGE_MODEL)
        except Exception as exc:
            logger.warning("FactVerificationAgent: model unavailable (%s)", exc)

    def verify(
        self,
        model_output: dict,
        source_articles: list[dict],
        expected_aspects: list[str] | None = None,
    ) -> dict:
        if model_output.get("error"):
            return _empty(0.0, 0.0, expected_aspects or [])

        if self._model:
            result = self._llm_verify(model_output, source_articles, expected_aspects or [])
            if result:
                return result

        return self._rule_based_verify(model_output, source_articles, expected_aspects or [])

    def _llm_verify(
        self, model_output: dict, source_articles: list[dict], expected_aspects: list[str]
    ) -> dict | None:
        try:
            sources_text = "\n\n".join(
                f"[{i+1}] {a.get('title','')}: {a.get('snippet','')[:500]}"
                for i, a in enumerate(source_articles)
            )
            aspects_text = "\n".join(f"- {a}" for a in expected_aspects)
            answer_text = model_output.get("answer", model_output.get("final_synthesis", ""))[:2000]
            question_text = model_output.get("question", "")

            prompt = _PROMPT.format(
                question=question_text,
                aspects=aspects_text,
                answer=answer_text,
                sources=sources_text,
            )

            t0 = time.perf_counter()
            resp = self._model.generate(prompt, system=_SYSTEM)
            latency_ms = (time.perf_counter() - t0) * 1000

            if resp["error"]:
                return None

            tokens = resp["tokens"].get("total", 0)
            rate = COST_PER_1K_TOKENS.get(_JUDGE_MODEL, 0.003)
            cost = (tokens / 1000) * rate

            from benchmark.utils.json_parser import extract_json
            data = extract_json(resp["content"], caller="FactVerificationAgent")
            if data is None:
                return None
            data["evaluator_cost_usd"] = round(cost, 5)
            data["evaluator_tokens"] = tokens
            data["evaluator_latency_ms"] = round(latency_ms, 1)
            # Backward compat alias
            data.setdefault("accuracy_score", data.get("aspect_coverage_score", 0))
            return data
        except Exception as exc:
            logger.warning("FactVerificationAgent LLM error: %s", exc)
            return None

    def _rule_based_verify(
        self, model_output: dict, source_articles: list[dict], expected_aspects: list[str]
    ) -> dict:
        answer = (model_output.get("answer", model_output.get("final_synthesis", ""))).lower()
        source_tokens: set[str] = set()
        for a in source_articles:
            source_tokens.update(re.findall(r"\b\w{5,}\b", a.get("snippet", "").lower()))

        answer_tokens = set(re.findall(r"\b\w{5,}\b", answer))
        overlap_ratio = len(answer_tokens & source_tokens) / max(len(answer_tokens), 1)
        accuracy = min(10.0, overlap_ratio * 15)

        # Simple aspect coverage: check if key words from each aspect appear in answer
        covered = 0.0
        aspect_results = []
        for asp in expected_aspects:
            asp_words = set(re.findall(r"\b\w{4,}\b", asp.lower()))
            matched = len(asp_words & answer_tokens) / max(len(asp_words), 1)
            if matched >= 0.5:
                covered += 1.0
                status = "yes"
            elif matched >= 0.25:
                covered += 0.5
                status = "partial"
            else:
                status = "no"
            aspect_results.append({"aspect": asp, "covered": status, "evidence": ""})

        coverage_score = (covered / max(len(expected_aspects), 1)) * 10

        return {
            "aspect_coverage": aspect_results,
            "aspect_coverage_score": round(coverage_score, 1),
            "accuracy_score": round(accuracy, 1),
            "hallucinations": [],
            "misinterpretations": [],
            "total_claims_checked": len(answer_tokens),
            "evaluator_cost_usd": 0.0,
            "evaluator_tokens": 0,
            "evaluator_latency_ms": 0.0,
        }


def _empty(coverage: float, accuracy: float, aspects: list[str]) -> dict:
    return {
        "aspect_coverage": [{"aspect": a, "covered": "no", "evidence": ""} for a in aspects],
        "aspect_coverage_score": coverage,
        "accuracy_score": accuracy,
        "hallucinations": ["Model returned error"],
        "misinterpretations": [],
        "total_claims_checked": 0,
        "evaluator_cost_usd": 0.0,
        "evaluator_tokens": 0,
        "evaluator_latency_ms": 0.0,
    }
