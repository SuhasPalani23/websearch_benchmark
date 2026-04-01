"""
Perplexity Search retriever.

Uses the dedicated /search endpoint (NOT chat completions).
Returns structured results with real titles, URLs, snippets, and dates.
"""
from __future__ import annotations

from benchmark.config import PERPLEXITY_API_KEY
from benchmark.retrievers.base import BaseRetriever, SearchResult
from benchmark.utils.logger import get_logger
from benchmark.utils.retry import retry_on_rate_limit

logger = get_logger(__name__)

_SEARCH_URL = "https://api.perplexity.ai/search"


class PerplexityRetriever(BaseRetriever):

    def __init__(self, model_name: str = "sonar") -> None:
        self.name = model_name
        self._available = bool(PERPLEXITY_API_KEY)
        if not self._available:
            logger.warning("PerplexityRetriever(%s): PERPLEXITY_API_KEY not set", model_name)

    def search(self, query: str, num_results: int = 3) -> list[SearchResult]:
        if not self._available:
            return []
        try:
            data = self._post(query, num_results)

            results: list[SearchResult] = []
            for item in data.get("results", [])[:num_results]:
                # Snippet can be very long (20K+), truncate to 700 chars
                snippet = item.get("snippet", "")[:700]
                results.append(SearchResult(
                    title=item.get("title", ""),
                    url=item.get("url", ""),
                    snippet=snippet,
                    published_date=item.get("date", item.get("last_updated", "")),
                    source=self.name,
                ))

            logger.info(
                "PerplexityRetriever(%s): %d results for '%s'",
                self.name, len(results), query[:60],
            )
            return results

        except Exception as exc:
            logger.error("PerplexityRetriever(%s) error: %s", self.name, exc)
            return []

    @staticmethod
    @retry_on_rate_limit(max_retries=3, base_delay=3.0)
    def _post(query: str, max_results: int) -> dict:
        import requests
        headers = {
            "Authorization": f"Bearer {PERPLEXITY_API_KEY}",
            "Content-Type": "application/json",
        }
        payload = {
            "query": query,
            "max_results": max_results,
        }
        resp = requests.post(_SEARCH_URL, headers=headers, json=payload, timeout=30)
        resp.raise_for_status()
        return resp.json()
