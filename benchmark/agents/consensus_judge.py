"""
Agent 7 – Comparative Consensus Judge (Master Agent).

Ranks models using average scores across all benchmark questions.
Only models with at least one successful answer participate.
"""
from __future__ import annotations

import json
import re
import time

from benchmark.config import COST_PER_1K_TOKENS
from benchmark.utils.logger import get_logger

logger = get_logger(__name__)

_JUDGE_MODEL = "gpt-4.1-mini"
_SYSTEM = "You are an impartial AI benchmark judge. Respond ONLY with valid JSON."

_PROMPT = """
You are ranking {n} AI models on a standardized web search + reasoning benchmark.

Each model answered {q} research questions. Scores are averages across all questions.

SCORING KEY:
- avg_fidelity (0-10): Did the model use retrieved sources, not training data?
- avg_coverage (0-10): Did the model cover the expected answer aspects?
- avg_accuracy (0-10): Were the claims accurate vs source material?
- avg_freshness (0-10): Did the model prioritize current information?
- composite (0-10): Weighted overall score

COMPOSITE WEIGHTS: coverage×0.40 + fidelity×0.30 + accuracy×0.15 + freshness×0.15

MODEL SCORES:
{scores_summary}

Tasks:
1. Rank all models from best (#1) to worst.
2. Identify category winners.
3. Justify the winner selection in 2-3 sentences.

Respond with this exact JSON (no markdown):
{{
  "rankings": [
    {{"rank": 1, "model": "", "provider": "", "composite_score": 0.0, "reasoning": ""}}
  ],
  "winner": "",
  "winner_provider": "",
  "category_winners": {{
    "best_overall": "",
    "best_aspect_coverage": "",
    "best_source_fidelity": "",
    "best_cost_performance": ""
  }},
  "justification": ""
}}
"""


class ConsensusJudge:
    def __init__(self) -> None:
        self._model = None
        try:
            from benchmark.models.openai_model import OpenAIModel
            self._model = OpenAIModel(_JUDGE_MODEL)
        except Exception as exc:
            logger.warning("ConsensusJudge: model unavailable (%s)", exc)

    def judge(self, model_outputs: dict, evaluation_scores: dict) -> dict:
        # Separate successful from failed
        successful = {m: o for m, o in model_outputs.items() if not o.get("error")}
        failed = {m: o for m, o in model_outputs.items() if o.get("error")}
        successful_scores = {m: s for m, s in evaluation_scores.items() if m in successful}

        logger.info("ConsensusJudge: %d successful, %d failed", len(successful), len(failed))
        judge_cost = {"cost_usd": 0.0, "tokens": 0, "latency_ms": 0.0}

        if self._model and successful:
            result = self._llm_judge(successful, successful_scores, judge_cost)
            if result:
                result["failed_models"] = list(failed.keys())
                result["judge_cost"] = judge_cost
                return result

        result = self._rule_based_judge(successful, successful_scores)
        result["failed_models"] = list(failed.keys())
        result["judge_cost"] = judge_cost
        return result

    def _build_scores_summary(self, evaluation_scores: dict) -> str:
        lines = []
        for model, scores in evaluation_scores.items():
            rt = scores.get("reasoning_trace", {})
            fv = scores.get("fact_verification", {})
            tc = scores.get("temporal_consistency", {})
            lines.append(
                f"  {model}:\n"
                f"    fidelity={rt.get('fidelity_score', 'N/A')}/10  "
                f"coverage={fv.get('accuracy_score', 'N/A')}/10  "
                f"freshness={tc.get('freshness_score', 'N/A')}/10"
            )
        return "\n".join(lines)

    def _llm_judge(self, model_outputs: dict, evaluation_scores: dict, judge_cost: dict) -> dict | None:
        try:
            n = len(model_outputs)
            q = max(
                (len(v) for v in model_outputs.values() if isinstance(v, dict)), default=1
            )
            scores_summary = self._build_scores_summary(evaluation_scores)
            prompt = _PROMPT.format(n=n, q=q, scores_summary=scores_summary)

            t0 = time.perf_counter()
            resp = self._model.generate(prompt, system=_SYSTEM)
            latency_ms = (time.perf_counter() - t0) * 1000

            if resp["error"]:
                return None

            tokens = resp["tokens"].get("total", 0)
            rate = COST_PER_1K_TOKENS.get(_JUDGE_MODEL, 0.003)
            judge_cost["cost_usd"] = round((tokens / 1000) * rate, 5)
            judge_cost["tokens"] = tokens
            judge_cost["latency_ms"] = round(latency_ms, 1)

            from benchmark.utils.json_parser import extract_json
            return extract_json(resp["content"], caller="ConsensusJudge")
        except Exception as exc:
            logger.warning("ConsensusJudge LLM error: %s", exc)
            return None

    def _rule_based_judge(self, model_outputs: dict, evaluation_scores: dict) -> dict:
        composites: list[tuple[str, float]] = []
        for model, scores in evaluation_scores.items():
            fidelity = scores.get("reasoning_trace", {}).get("fidelity_score", 5) or 5
            coverage = scores.get("fact_verification", {}).get("accuracy_score", 5) or 5
            freshness = scores.get("temporal_consistency", {}).get("freshness_score", 5) or 5
            composite = round(fidelity * 0.30 + coverage * 0.40 + freshness * 0.15 + coverage * 0.15, 2)
            composites.append((model, composite))

        composites.sort(key=lambda x: x[1], reverse=True)

        rankings = [
            {
                "rank": i + 1,
                "model": m,
                "provider": model_outputs.get(m, {}).get("provider", "unknown"),
                "composite_score": s,
                "reasoning": f"Composite score {s}/10",
            }
            for i, (m, s) in enumerate(composites)
        ]

        winner = rankings[0]["model"] if rankings else "N/A"
        winner_provider = rankings[0]["provider"] if rankings else "N/A"

        best_fidelity = max(
            evaluation_scores,
            key=lambda m: evaluation_scores[m].get("reasoning_trace", {}).get("fidelity_score", 0) or 0,
            default="N/A",
        )
        best_coverage = max(
            evaluation_scores,
            key=lambda m: evaluation_scores[m].get("fact_verification", {}).get("accuracy_score", 0) or 0,
            default="N/A",
        )

        return {
            "rankings": rankings,
            "winner": winner,
            "winner_provider": winner_provider,
            "category_winners": {
                "best_overall": winner,
                "best_aspect_coverage": best_coverage,
                "best_source_fidelity": best_fidelity,
                "best_cost_performance": "N/A",
            },
            "justification": (
                f"Rule-based ranking: composite = coverage×0.40 + fidelity×0.30 + "
                f"accuracy×0.15 + freshness×0.15. Winner: {winner} ({composites[0][1] if composites else 0}/10)."
            ),
        }
