"""
Agent 2 – Retrieval Auditor.

Deduplicates, ranks, and scores raw search results.
"""
from __future__ import annotations

import json
import re
from urllib.parse import urlparse

from benchmark.retrievers.base import SearchResult
from benchmark.utils.logger import get_logger

logger = get_logger(__name__)

_SYSTEM = "You are a search quality evaluator. Respond ONLY with valid JSON."

_PROMPT = """
Evaluate these search results for the topic: "{topic}"

Results:
{results_json}

Tasks:
1. Remove duplicates (same URL or near-identical snippets)
2. Remove spam / low-quality sources
3. Score each unique result:
   - relevance: 0-10 (how relevant to the topic)
   - authority: 0-10 (source credibility)
   - freshness: 0-10 (how recent)
4. Return top {n} results sorted by combined score

Respond with this exact JSON (no markdown):
{{
  "filtered_results": [
    {{"title": "", "url": "", "snippet": "", "published_date": "", "source": "",
      "relevance": 0, "authority": 0, "freshness": 0}}
  ],
  "scores": {{
    "precision": 0,
    "recall": 0,
    "authority": 0
  }}
}}
"""

_LOW_QUALITY_DOMAINS = {"reddit.com", "quora.com", "answers.yahoo.com"}


class RetrievalAuditor:
    def __init__(self) -> None:
        self._model = None
        try:
            from benchmark.models.openai_model import OpenAIModel
            self._model = OpenAIModel("gpt-4.1-mini")
        except Exception as exc:
            logger.warning("RetrievalAuditor: Claude unavailable (%s), using rule-based", exc)

    def audit(self, results: list[SearchResult], topic: str, top_n: int = 3) -> dict:
        """Return audited results with scores."""
        # Always apply rule-based dedup first
        deduped = self._deduplicate(results)

        if self._model and deduped:
            llm_result = self._llm_audit(deduped, topic, top_n)
            if llm_result:
                return llm_result

        return self._rule_based_audit(deduped, topic, top_n)

    def _deduplicate(self, results: list[SearchResult]) -> list[SearchResult]:
        seen_urls: set[str] = set()
        seen_snippets: set[str] = set()
        unique: list[SearchResult] = []
        for r in results:
            url = r.get("url", "").strip()
            snippet_key = r.get("snippet", "")[:80].lower()
            domain = urlparse(url).netloc.lower().lstrip("www.")
            if url in seen_urls or (url and snippet_key in seen_snippets):
                continue
            if domain in _LOW_QUALITY_DOMAINS:
                continue
            seen_urls.add(url)
            seen_snippets.add(snippet_key)
            unique.append(r)
        return unique

    def _llm_audit(self, results: list[SearchResult], topic: str, top_n: int) -> dict | None:
        try:
            results_json = json.dumps(results[:10], ensure_ascii=False, indent=2)
            prompt = _PROMPT.format(topic=topic, results_json=results_json, n=top_n)
            resp = self._model.generate(prompt, system=_SYSTEM)
            if resp["error"]:
                return None
            from benchmark.utils.json_parser import extract_json
            data = extract_json(resp["content"], caller="RetrievalAuditor")
            return data
        except Exception as exc:
            logger.warning("RetrievalAuditor LLM error: %s", exc)
            return None

    def _rule_based_audit(self, results: list[SearchResult], topic: str, top_n: int) -> dict:
        # Simple scoring: prefer results with non-empty snippet and published_date
        def _score(r: SearchResult) -> float:
            s = 5.0
            if r.get("snippet"):
                s += 2.0
            if r.get("published_date"):
                s += 2.0
            if r.get("title"):
                s += 1.0
            return s

        sorted_results = sorted(results, key=_score, reverse=True)[:top_n]
        avg = lambda lst: sum(lst) / len(lst) if lst else 0.0  # noqa: E731
        scores = [_score(r) for r in sorted_results]
        return {
            "filtered_results": [
                {**r, "relevance": 6, "authority": 5, "freshness": 5}
                for r in sorted_results
            ],
            "scores": {
                "precision": round(avg(scores), 1),
                "recall": 5.0,
                "authority": 5.0,
            },
        }
