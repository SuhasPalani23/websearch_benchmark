"""
Search Evaluator Agent.

Each model scores the raw search results from ALL search APIs for a question.
All APIs' results are shown in a single prompt so the model can compare them.
This removes single-judge bias — every model is a judge.
"""
from __future__ import annotations

import concurrent.futures
import json
import threading
import time

from benchmark.config import COST_PER_1K_TOKENS, MAX_CONCURRENT_MODELS, MODELS
from benchmark.utils.json_parser import extract_json
from benchmark.utils.logger import get_logger
from benchmark.utils.metrics import get_tracker

logger = get_logger(__name__)

_SYSTEM = (
    "You are a search quality evaluator. "
    "Respond ONLY with valid JSON. Be objective and fair."
)

_PROMPT = """
You are evaluating search engine results from {n_apis} different search APIs
for the following research question:

QUESTION: {question}

Below are the results returned by each search API. Rate each API's results.

{api_results_block}

For EACH search API above, score on these criteria (0-10):
- relevance: How well do results answer the question?
- coverage: Do results cover multiple angles/aspects of the question?
- authority: Are sources trustworthy and authoritative?
- freshness: Are results recent and up-to-date?

Also pick the single best API and explain why in one sentence.

IMPORTANT: Use the exact API names as shown in brackets above (lowercase).

Respond with this exact JSON:
{{
  "scores": {{
    "api_name": {{"relevance": 0, "coverage": 0, "authority": 0, "freshness": 0}}
  }},
  "best_api": "api_name",
  "reasoning": "one sentence"
}}
"""

_PROVIDER_CONCURRENCY = {
    "openai": 5,
    "gemini": 1,
}


def _format_api_results(search_results: dict[str, list[dict]]) -> str:
    blocks = []
    for api, articles in search_results.items():
        lines = [f"=== [{api}] ({len(articles)} results) ==="]
        for i, a in enumerate(articles, 1):
            lines.append(
                f"  [{i}] {a.get('title', 'Untitled')}\n"
                f"      URL: {a.get('url', 'N/A')}\n"
                f"      Date: {a.get('published_date', 'unknown')}\n"
                f"      Snippet: {a.get('snippet', '')[:300]}"
            )
        if not articles:
            lines.append("  (no results returned)")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _run_one(model_name: str, provider: str, question_id: str,
             question_text: str, search_results: dict, sema: threading.Semaphore):
    from benchmark.models import get_model

    with sema:
        model = get_model(model_name)
        if model is None:
            return model_name, question_id, {"error": f"{model_name} unavailable"}

        block = _format_api_results(search_results)
        prompt = _PROMPT.format(
            n_apis=len(search_results),
            question=question_text,
            api_results_block=block,
        )

        t0 = time.perf_counter()
        resp = model.generate(prompt, system=_SYSTEM)
        latency_ms = (time.perf_counter() - t0) * 1000

        if resp["error"]:
            return model_name, question_id, {"error": resp["error"]}

        tracker = get_tracker()
        tracker.record(model_name, provider, latency_ms, resp["tokens"].get("total", 0))

        data = extract_json(resp["content"], caller=f"SearchEval({model_name})")
        if data is None:
            return model_name, question_id, {"error": "JSON parse failed"}

        data["tokens"] = resp["tokens"]
        data["latency_ms"] = round(latency_ms, 1)
        return model_name, question_id, data


class SearchEvaluator:
    """Each model evaluates search results for each question. All models are judges."""

    def evaluate_all(
        self,
        questions: list[dict],
        search_results: dict[str, dict[str, list[dict]]],
    ) -> dict[str, dict[str, dict]]:
        """
        Args:
            questions: list of Question dicts
            search_results: {question_id: {api_name: [articles]}}

        Returns:
            {model_name: {question_id: {scores: {...}, best_api: ...}}}
        """
        all_models = [(m, p) for p, names in MODELS.items() for m in names]

        provider_semas = {}
        for provider in {p for _, p in all_models}:
            limit = _PROVIDER_CONCURRENCY.get(provider, MAX_CONCURRENT_MODELS)
            provider_semas[provider] = threading.Semaphore(limit)

        tasks = []
        for q in questions:
            q_id, q_text = q["id"], q["question"]
            q_results = search_results.get(q_id, {})
            if not q_results:
                continue
            for model_name, provider in all_models:
                tasks.append((model_name, provider, q_id, q_text, q_results,
                              provider_semas[provider]))

        logger.info("SearchEvaluator: %d tasks (%d models × %d questions)",
                     len(tasks), len(all_models), len(questions))

        results: dict[str, dict[str, dict]] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_CONCURRENT_MODELS) as pool:
            futures = {pool.submit(_run_one, *t): (t[0], t[2]) for t in tasks}
            for fut in concurrent.futures.as_completed(futures):
                mn, qid = futures[fut]
                try:
                    model_name, question_id, data = fut.result(timeout=300)
                    results.setdefault(model_name, {})[question_id] = data
                    status = "OK" if not data.get("error") else "ERR"
                    logger.info("SearchEvaluator: %s / %s → %s", model_name, question_id, status)
                except Exception as exc:
                    logger.error("SearchEvaluator: %s / %s crashed: %s", mn, qid, exc)
                    results.setdefault(mn, {})[qid] = {"error": str(exc)}

        return results
