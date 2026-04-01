"""
SerpAPI (Google) retriever.
"""
from __future__ import annotations

from benchmark.config import API_TIMEOUT, SERPAPI_API_KEY
from benchmark.retrievers.base import BaseRetriever, SearchResult
from benchmark.utils.logger import get_logger
from benchmark.utils.retry import http_get_with_retry

logger = get_logger(__name__)

_API_URL = "https://serpapi.com/search.json"


class SerpAPIRetriever(BaseRetriever):
    name = "serpapi"

    def __init__(self) -> None:
        self._available = bool(SERPAPI_API_KEY)
        if not self._available:
            logger.warning("SerpAPIRetriever: SERPAPI_API_KEY not set – skipping")

    def search(self, query: str, num_results: int = 3) -> list[SearchResult]:
        if not self._available:
            return []
        try:
            params = {
                "engine": "google",
                "q": query,
                "api_key": SERPAPI_API_KEY,
                "num": num_results,
                "tbm": "nws",
            }
            resp = http_get_with_retry(_API_URL, params=params, timeout=API_TIMEOUT)
            data = resp.json()

            results: list[SearchResult] = []
            items = data.get("news_results", data.get("organic_results", []))
            for item in items[:num_results]:
                results.append(
                    SearchResult(
                        title=item.get("title", ""),
                        url=item.get("link", ""),
                        snippet=item.get("snippet", ""),
                        published_date=item.get("date", ""),
                        source=self.name,
                    )
                )
            logger.info("SerpAPIRetriever: %d results for '%s'", len(results), query[:60])
            return results
        except Exception as exc:
            logger.error("SerpAPIRetriever error: %s", exc)
            return []
