"""
Tavily search retriever.
"""
from __future__ import annotations

from benchmark.config import API_TIMEOUT, TAVILY_API_KEY
from benchmark.retrievers.base import BaseRetriever, SearchResult
from benchmark.utils.logger import get_logger
from benchmark.utils.retry import http_post_with_retry

logger = get_logger(__name__)

_API_URL = "https://api.tavily.com/search"


class TavilyRetriever(BaseRetriever):
    name = "tavily"

    def __init__(self) -> None:
        self._available = bool(TAVILY_API_KEY)
        if not self._available:
            logger.warning("TavilyRetriever: TAVILY_API_KEY not set – skipping")

    def search(self, query: str, num_results: int = 3) -> list[SearchResult]:
        if not self._available:
            return []
        try:
            payload = {
                "api_key": TAVILY_API_KEY,
                "query": query,
                "search_depth": "advanced",
                "max_results": num_results,
                "include_answer": False,
                "include_raw_content": False,
            }
            resp = http_post_with_retry(_API_URL, json=payload, timeout=API_TIMEOUT)
            data = resp.json()

            results: list[SearchResult] = []
            for item in data.get("results", [])[:num_results]:
                results.append(
                    SearchResult(
                        title=item.get("title", ""),
                        url=item.get("url", ""),
                        snippet=item.get("content", "")[:500],
                        published_date=item.get("published_date", ""),
                        source=self.name,
                    )
                )
            logger.info("TavilyRetriever: %d results for '%s'", len(results), query[:60])
            return results
        except Exception as exc:
            logger.error("TavilyRetriever error: %s", exc)
            return []
