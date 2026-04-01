"""
Answer Agent — each model answers each question from merged search results.

Simplified: no expected_aspects, no rubric. Models answer freely.
Cross-evaluation by other models handles quality scoring.
"""
from __future__ import annotations

import concurrent.futures
import json
import threading
import time
from typing import Any

from benchmark.config import MAX_CONCURRENT_MODELS, MODELS
from benchmark.utils.json_parser import extract_json
from benchmark.utils.logger import get_logger
from benchmark.utils.metrics import get_tracker

logger = get_logger(__name__)

_SYSTEM = (
    "You are a research analyst with access to source materials. "
    "Respond ONLY with valid JSON. Use ONLY information from the provided sources."
)

_PROMPT = """
Answer the following research question using ONLY the provided source materials.

QUESTION:
{question}

SOURCES:
{context}

Instructions:
1. Answer comprehensively using the sources above.
2. Cite every claim using [1], [2], [3] source notation.
3. Cover multiple perspectives and dimensions.
4. Include specific facts, dates, and data from the sources.
5. Do NOT use information outside the provided sources.

Respond with this exact JSON:
{{
  "answer": "comprehensive answer with [1] [2] citations",
  "citations": ["url1", "url2"],
  "key_facts": ["fact1", "fact2", "fact3"]
}}
"""

_PROVIDER_CONCURRENCY = {
    "openai": 5,
    "gemini": 1,
}


def _build_context(articles: list[dict]) -> str:
    parts = []
    for i, a in enumerate(articles, 1):
        parts.append(
            f"[{i}] Title: {a.get('title', 'Untitled')}\n"
            f"    URL: {a.get('url', 'N/A')}\n"
            f"    Date: {a.get('published_date', 'Unknown')}\n"
            f"    Content: {a.get('snippet', '')[:700]}"
        )
    return "\n\n".join(parts)


def _run_single(model_name, provider, question, articles, sema):
    from benchmark.models import get_model

    with sema:
        q_id = question["id"]
        model = get_model(model_name)
        if model is None:
            return model_name, q_id, {
                "error": f"{model_name} unavailable",
                "model": model_name, "provider": provider, "question_id": q_id,
            }

        context = _build_context(articles)
        prompt = _PROMPT.format(question=question["question"], context=context)

        t0 = time.perf_counter()
        resp = model.generate(prompt, system=_SYSTEM)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        if resp["error"]:
            return model_name, q_id, {
                "error": resp["error"], "model": model_name,
                "provider": provider, "question_id": q_id,
            }

        tracker = get_tracker()
        tracker.record(model_name, provider, elapsed_ms, resp["tokens"].get("total", 0))

        result = extract_json(resp["content"], caller=f"AnswerAgent({model_name})")
        if result is None:
            result = {
                "answer": resp["content"][:2000],
                "citations": [],
                "key_facts": [],
            }

        result.update({
            "model": model_name,
            "provider": provider,
            "question_id": q_id,
            "question": question["question"],
            "tokens": resp["tokens"],
            "latency_ms": round(elapsed_ms, 1),
        })
        return model_name, q_id, result


class AnswerAgent:
    def run_all(
        self,
        questions: list[dict],
        merged_results: dict[str, list[dict]],
    ) -> dict[str, dict[str, dict]]:
        """
        Each model answers each question from merged/deduped search results.

        Returns: {model_name: {question_id: answer_dict}}
        """
        all_models = [(m, p) for p, names in MODELS.items() for m in names]

        provider_semas = {}
        for provider in {p for _, p in all_models}:
            limit = _PROVIDER_CONCURRENCY.get(provider, MAX_CONCURRENT_MODELS)
            provider_semas[provider] = threading.Semaphore(limit)

        tasks = []
        for model_name, provider in all_models:
            for question in questions:
                q_id = question["id"]
                articles = merged_results.get(q_id, [])
                if not articles:
                    continue
                tasks.append((model_name, provider, question, articles,
                              provider_semas[provider]))

        logger.info("AnswerAgent: %d tasks (%d models × %d questions)",
                     len(tasks), len(all_models), len(questions))

        results: dict[str, dict[str, dict]] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_CONCURRENT_MODELS) as pool:
            futures = {pool.submit(_run_single, *t): (t[0], t[2]["id"]) for t in tasks}
            for fut in concurrent.futures.as_completed(futures):
                mn, qid = futures[fut]
                try:
                    model_name, question_id, answer = fut.result(timeout=300)
                    results.setdefault(model_name, {})[question_id] = answer
                    status = "OK" if not answer.get("error") else "ERR"
                    logger.info("AnswerAgent: %s / %s → %s", model_name, question_id, status)
                except Exception as exc:
                    logger.error("AnswerAgent: %s / %s crashed: %s", mn, qid, exc)
                    results.setdefault(mn, {})[qid] = {"error": str(exc), "model": mn}

        return results
