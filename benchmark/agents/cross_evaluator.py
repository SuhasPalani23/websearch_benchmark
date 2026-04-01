"""
Cross Evaluator Agent.

Every model ranks every other model's answer (anonymized as Model A, B, C…).
Self-scores are discarded to prevent self-bias.
"""
from __future__ import annotations

import concurrent.futures
import random
import string
import threading
import time

from benchmark.config import MAX_CONCURRENT_MODELS, MODELS
from benchmark.utils.json_parser import extract_json
from benchmark.utils.logger import get_logger
from benchmark.utils.metrics import get_tracker

logger = get_logger(__name__)

_SYSTEM = (
    "You are an impartial answer quality evaluator. "
    "Respond ONLY with valid JSON. Judge purely on quality, not style."
)

_PROMPT = """
You are evaluating answers to the following research question from different AI models.
The answers are anonymized. Judge each answer on:

- relevance (0-10): Does the answer directly address the question?
- accuracy (0-10): Are claims well-supported and factually sound?
- depth (0-10): How thorough and insightful is the answer?
- citation_quality (0-10): Does the answer cite sources properly?

QUESTION: {question}

{answers_block}

Score ALL answers and pick the best one. Respond with this exact JSON:
{{
  "scores": {{
    "A": {{"relevance": 0, "accuracy": 0, "depth": 0, "citation_quality": 0}},
    "B": {{"relevance": 0, "accuracy": 0, "depth": 0, "citation_quality": 0}}
  }},
  "best": "A",
  "reasoning": "one sentence explanation"
}}
"""

_PROVIDER_CONCURRENCY = {
    "openai": 5,
    "gemini": 1,
}

_LABELS = list(string.ascii_uppercase)  # A, B, C, …


def _build_answers_block(answers: list[tuple[str, str]], label_map: dict) -> str:
    """Build anonymized answer block. answers = [(model_name, answer_text)]"""
    parts = []
    for model_name, answer_text in answers:
        label = label_map[model_name]
        # Truncate long answers to keep prompt manageable
        truncated = answer_text[:1500] + ("…" if len(answer_text) > 1500 else "")
        parts.append(f"=== [Model {label}] ===\n{truncated}")
    return "\n\n".join(parts)


def _run_one(judge_model: str, provider: str, question_id: str,
             question_text: str, answers: list[tuple[str, str]],
             label_map: dict, sema: threading.Semaphore):
    from benchmark.models import get_model

    with sema:
        model = get_model(judge_model)
        if model is None:
            return judge_model, question_id, {"error": f"{judge_model} unavailable"}

        block = _build_answers_block(answers, label_map)
        prompt = _PROMPT.format(question=question_text, answers_block=block)

        t0 = time.perf_counter()
        resp = model.generate(prompt, system=_SYSTEM)
        latency_ms = (time.perf_counter() - t0) * 1000

        if resp["error"]:
            return judge_model, question_id, {"error": resp["error"]}

        tracker = get_tracker()
        tracker.record(judge_model, provider, latency_ms, resp["tokens"].get("total", 0))

        data = extract_json(resp["content"], caller=f"CrossEval({judge_model})")
        if data is None:
            return judge_model, question_id, {"error": "JSON parse failed"}

        data["label_map"] = label_map
        data["tokens"] = resp["tokens"]
        data["latency_ms"] = round(latency_ms, 1)
        return judge_model, question_id, data


class CrossEvaluator:
    """Every model judges every other model's answers. Self-scores removed."""

    def evaluate_all(
        self,
        questions: list[dict],
        model_answers: dict[str, dict[str, dict]],
    ) -> dict:
        """
        Args:
            questions: list of Question dicts
            model_answers: {model_name: {question_id: answer_dict}}

        Returns:
            {
                "raw": {judge_model: {question_id: {scores, best, ...}}},
                "label_maps": {question_id: {model_name: label}},
                "aggregated": {model_name: {avg_relevance, avg_accuracy, ...}},
            }
        """
        all_models = [(m, p) for p, names in MODELS.items() for m in names]
        model_names = [m for m, _ in all_models]

        provider_semas = {}
        for provider in {p for _, p in all_models}:
            limit = _PROVIDER_CONCURRENCY.get(provider, MAX_CONCURRENT_MODELS)
            provider_semas[provider] = threading.Semaphore(limit)

        # Build per-question label maps (randomized to prevent position bias)
        label_maps: dict[str, dict[str, str]] = {}
        for q in questions:
            q_id = q["id"]
            # Models that actually have an answer for this question
            answering_models = [
                m for m in model_names
                if q_id in model_answers.get(m, {})
                and not model_answers[m][q_id].get("error")
            ]
            shuffled = answering_models[:]
            random.shuffle(shuffled)
            label_maps[q_id] = {m: _LABELS[i] for i, m in enumerate(shuffled)}

        # Build tasks
        tasks = []
        for q in questions:
            q_id, q_text = q["id"], q["question"]
            lmap = label_maps.get(q_id, {})
            if len(lmap) < 2:
                continue  # need at least 2 answers to compare

            # Collect anonymized answers
            answers = []
            for m_name, label in sorted(lmap.items(), key=lambda x: x[1]):
                ans = model_answers.get(m_name, {}).get(q_id, {})
                ans_text = ans.get("answer", ans.get("final_synthesis", ""))
                if not ans_text:
                    ans_text = "(empty answer)"
                answers.append((m_name, ans_text))

            for judge_model, provider in all_models:
                tasks.append((
                    judge_model, provider, q_id, q_text, answers,
                    lmap, provider_semas[provider],
                ))

        logger.info("CrossEvaluator: %d tasks (%d judges × %d questions)",
                     len(tasks), len(all_models), len(questions))

        raw: dict[str, dict[str, dict]] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_CONCURRENT_MODELS) as pool:
            futures = {pool.submit(_run_one, *t): (t[0], t[2]) for t in tasks}
            for fut in concurrent.futures.as_completed(futures):
                mn, qid = futures[fut]
                try:
                    judge, question_id, data = fut.result(timeout=300)
                    raw.setdefault(judge, {})[question_id] = data
                    status = "OK" if not data.get("error") else "ERR"
                    logger.info("CrossEvaluator: %s judging %s → %s", judge, question_id, status)
                except Exception as exc:
                    logger.error("CrossEvaluator: %s / %s crashed: %s", mn, qid, exc)
                    raw.setdefault(mn, {})[qid] = {"error": str(exc)}

        aggregated = self._aggregate(raw, label_maps, model_names)

        return {
            "raw": raw,
            "label_maps": label_maps,
            "aggregated": aggregated,
        }

    def _aggregate(self, raw: dict, label_maps: dict, model_names: list[str]) -> dict:
        """
        Average scores per model across all judges and questions.
        Exclude self-scores (judge scoring itself).
        """
        # Reverse label maps: {question_id: {label: model_name}}
        reverse_maps = {}
        for q_id, lmap in label_maps.items():
            reverse_maps[q_id] = {v: k for k, v in lmap.items()}

        # Collect scores per model (excluding self-judging)
        model_scores: dict[str, list[dict]] = {m: [] for m in model_names}

        for judge_model, q_scores in raw.items():
            for q_id, data in q_scores.items():
                if data.get("error"):
                    continue
                scores = data.get("scores", {})
                rmap = reverse_maps.get(q_id, {})

                for label, score_dict in scores.items():
                    actual_model = rmap.get(label)
                    if actual_model is None:
                        continue
                    # Skip self-score
                    if actual_model == judge_model:
                        continue
                    if isinstance(score_dict, dict):
                        model_scores[actual_model].append(score_dict)

        # Average
        aggregated = {}
        for model_name, score_list in model_scores.items():
            if not score_list:
                aggregated[model_name] = {
                    "avg_relevance": 0, "avg_accuracy": 0,
                    "avg_depth": 0, "avg_citation_quality": 0,
                    "overall": 0, "n_judgments": 0,
                }
                continue

            def avg(key):
                vals = [s.get(key, 0) or 0 for s in score_list]
                return round(sum(vals) / len(vals), 2)

            rel = avg("relevance")
            acc = avg("accuracy")
            dep = avg("depth")
            cit = avg("citation_quality")
            overall = round((rel + acc + dep + cit) / 4, 2)

            aggregated[model_name] = {
                "avg_relevance": rel,
                "avg_accuracy": acc,
                "avg_depth": dep,
                "avg_citation_quality": cit,
                "overall": overall,
                "n_judgments": len(score_list),
            }

        return aggregated
