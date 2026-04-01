"""
Agent 3 – LLM Summarization & Reasoning Agent.

Runs the summarization prompt against ALL configured models concurrently
and returns a dict keyed by model name.
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import json
import re
import time
from typing import Any

from benchmark.config import MAX_CONCURRENT_MODELS, MODELS
from benchmark.utils.logger import get_logger
from benchmark.utils.metrics import get_tracker

logger = get_logger(__name__)

_SYSTEM = (
    "You are an expert news analyst. Respond ONLY with valid JSON. "
    "Use ONLY the provided sources. Do NOT hallucinate."
)

_PROMPT_TEMPLATE = """
You have been given {n} news articles. Analyze them carefully.

Articles:
{articles_json}

Tasks:
1. Summarize each article individually (2-3 sentences each)
2. Extract 3-5 key insights across all articles
3. Provide a combined synthesis covering:
   - Key trends
   - Conflicts or disagreements between sources
   - Implications and future outlook

STRICT RULES:
- Use ONLY provided article content
- Cite sources by their index number [1], [2], [3]
- Do NOT add information from your training data
- Separate sections clearly

Respond with this exact JSON (no markdown):
{{
  "summaries": [
    {{"index": 1, "title": "", "summary": "", "url": ""}}
  ],
  "insights": [],
  "final_synthesis": ""
}}
"""


def _build_articles_text(articles: list[dict]) -> str:
    formatted = []
    for i, art in enumerate(articles, 1):
        formatted.append(
            f"[{i}] Title: {art.get('title', 'Untitled')}\n"
            f"    URL: {art.get('url', 'N/A')}\n"
            f"    Content: {art.get('snippet', '')[:600]}\n"
            f"    Date: {art.get('published_date', 'Unknown')}"
        )
    return "\n\n".join(formatted)


def _parse_response(text: str, model_name: str, articles: list[dict]) -> dict:
    text_clean = re.sub(r"```(?:json)?", "", text).strip()
    try:
        return json.loads(text_clean)
    except json.JSONDecodeError:
        logger.warning("SummarizationAgent(%s): JSON parse failed, using raw text", model_name)
        return {
            "summaries": [
                {"index": i + 1, "title": a.get("title", ""), "summary": a.get("snippet", "")[:200], "url": a.get("url", "")}
                for i, a in enumerate(articles)
            ],
            "insights": [],
            "final_synthesis": text[:1000],
        }


def _run_single_model(model_name: str, provider: str, articles: list[dict]) -> tuple[str, dict]:
    """Run summarization for a single model. Returns (model_name, result_dict)."""
    from benchmark.models import get_model

    tracker = get_tracker()
    model = get_model(model_name)
    if model is None:
        return model_name, {"error": f"Model {model_name} unavailable", "model": model_name, "provider": provider}

    articles_text = _build_articles_text(articles)
    prompt = _PROMPT_TEMPLATE.format(n=len(articles), articles_json=articles_text)

    start = time.perf_counter()
    resp = model.generate(prompt, system=_SYSTEM)
    elapsed_ms = (time.perf_counter() - start) * 1000

    if resp["error"]:
        return model_name, {"error": resp["error"], "model": model_name, "provider": provider}

    tracker.record(model_name, provider, elapsed_ms, resp["tokens"].get("total", 0))

    result = _parse_response(resp["content"], model_name, articles)
    result["model"] = model_name
    result["provider"] = provider
    result["tokens"] = resp["tokens"]
    result["latency_ms"] = round(elapsed_ms, 1)
    return model_name, result


class SummarizationAgent:
    def run_all_models(self, articles: list[dict]) -> dict[str, Any]:
        """Run all configured models against *articles* in parallel."""
        all_models = [(m, provider) for provider, names in MODELS.items() for m in names]

        results: dict[str, Any] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_CONCURRENT_MODELS) as pool:
            futures = {
                pool.submit(_run_single_model, model_name, provider, articles): model_name
                for model_name, provider in all_models
            }
            for future in concurrent.futures.as_completed(futures):
                try:
                    model_name, result = future.result(timeout=300)
                    results[model_name] = result
                    status = "OK" if not result.get("error") else f"ERR: {result['error'][:60]}"
                    logger.info("SummarizationAgent: %s → %s", model_name, status)
                except Exception as exc:
                    model_name = futures[future]
                    logger.error("SummarizationAgent: %s crashed: %s", model_name, exc)
                    results[model_name] = {"error": str(exc), "model": model_name}

        return results
