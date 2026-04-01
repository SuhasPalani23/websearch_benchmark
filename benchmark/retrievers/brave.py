"""
Brave Search API retriever.
"""
from __future__ import annotations

from benchmark.config import API_TIMEOUT, BRAVE_API_KEY
from benchmark.retrievers.base import BaseRetriever, SearchResult
from benchmark.utils.logger import get_logger
from benchmark.utils.retry import http_get_with_retry

logger = get_logger(__name__)

_API_URL = "https://api.search.brave.com/res/v1/web/search"


class BraveRetriever(BaseRetriever):
    name = "brave"

    def __init__(self) -> None:
        self._available = bool(BRAVE_API_KEY)
        if not self._available:
            logger.warning("BraveRetriever: BRAVE_API_KEY not set – skipping")

    def search(self, query: str, num_results: int = 3) -> list[SearchResult]:
        if not self._available:
            return []
        try:
            headers = {
                "Accept": "application/json",
                "Accept-Encoding": "gzip",
                "X-Subscription-Token": BRAVE_API_KEY,
            }
            params = {
                "q": query,
                "count": num_results,
                "freshness": "pw",
                "text_decorations": False,
            }
            resp = http_get_with_retry(
                _API_URL, headers=headers, params=params, timeout=API_TIMEOUT
            )
            data = resp.json()

            results: list[SearchResult] = []
            for item in data.get("web", {}).get("results", [])[:num_results]:
                results.append(
                    SearchResult(
                        title=item.get("title", ""),
                        url=item.get("url", ""),
                        snippet=item.get("description", ""),
                        published_date=item.get("page_age", ""),
                        source=self.name,
                    )
                )
            logger.info("BraveRetriever: %d results for '%s'", len(results), query[:60])
            return results
        except Exception as exc:
            logger.error("BraveRetriever error: %s", exc)
            return []
