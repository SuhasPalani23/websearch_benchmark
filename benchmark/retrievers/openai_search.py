"""
OpenAI web-search retriever using the Responses API with web_search_preview tool.

Extracts per-citation context from the response text using annotation
start/end indices, so each result gets its own relevant snippet.
"""
from __future__ import annotations

import re

from benchmark.config import API_TIMEOUT, OPENAI_API_KEY
from benchmark.retrievers.base import BaseRetriever, SearchResult
from benchmark.utils.logger import get_logger
from benchmark.utils.retry import http_post_with_retry

logger = get_logger(__name__)

_API_URL = "https://api.openai.com/v1/responses"


class OpenAISearchRetriever(BaseRetriever):
    name = "openai"

    def __init__(self) -> None:
        self._available = bool(OPENAI_API_KEY)
        if not self._available:
            logger.warning("OpenAISearchRetriever: OPENAI_API_KEY not set")

    def search(self, query: str, num_results: int = 3) -> list[SearchResult]:
        if not self._available:
            return []
        try:
            headers = {
                "Authorization": f"Bearer {OPENAI_API_KEY}",
                "Content-Type": "application/json",
            }
            payload = {
                "model": "gpt-4o",
                "tools": [{"type": "web_search_preview"}],
                "input": (
                    f"Find the {num_results} most recent news articles about: {query}. "
                    f"For each article provide: title, URL, brief summary, and publication date."
                ),
            }
            resp = http_post_with_retry(
                _API_URL, headers=headers, json=payload, timeout=API_TIMEOUT
            )
            data = resp.json()

            results: list[SearchResult] = []
            output = data.get("output", [])

            for item in output:
                if item.get("type") != "message":
                    continue

                content_blocks = item.get("content", [])
                for block in content_blocks:
                    if block.get("type") != "output_text":
                        continue

                    text = block.get("text", "")
                    annotations = block.get("annotations", [])

                    # Extract per-citation snippets using annotation positions
                    url_citations = [
                        a for a in annotations
                        if a.get("type") == "url_citation"
                    ]

                    seen_urls: set[str] = set()
                    for ann in url_citations[:num_results]:
                        url = ann.get("url", "")
                        if not url or url in seen_urls:
                            continue
                        seen_urls.add(url)

                        title = ann.get("title", "")
                        # Extract context around this citation
                        snippet = self._extract_citation_context(
                            text, ann.get("start_index"), ann.get("end_index")
                        )

                        results.append(SearchResult(
                            title=title,
                            url=url,
                            snippet=snippet,
                            published_date=self._extract_date(snippet),
                            source=self.name,
                        ))

                    # Fallback if no annotations
                    if not results and text:
                        results.append(SearchResult(
                            title=f"OpenAI: {query[:60]}",
                            url="",
                            snippet=text[:500],
                            published_date="",
                            source=self.name,
                        ))

            logger.info("OpenAISearchRetriever: %d results for '%s'",
                        len(results), query[:60])
            return results[:num_results]

        except Exception as exc:
            logger.error("OpenAISearchRetriever error: %s", exc)
            return []

    def _extract_citation_context(
        self, text: str, start: int | None, end: int | None
    ) -> str:
        """Extract ~400 chars of context around a citation annotation."""
        if start is not None and end is not None and text:
            # Take text from the beginning of the sentence to ~300 chars after
            ctx_start = max(0, start - 200)
            ctx_end = min(len(text), end + 200)
            # Snap to sentence boundaries
            chunk = text[ctx_start:ctx_end]
            # Clean up citation markers like [1], [2]
            chunk = re.sub(r"\u3010.*?\u3011", "", chunk)  # remove 【...】 markers
            return chunk.strip()[:500]

        # No position info — return first 400 chars
        return text[:400].strip() if text else ""

    def _extract_date(self, snippet: str) -> str:
        patterns = [
            r"(\d{4}-\d{2}-\d{2})",
            r"(\w+ \d{1,2},? \d{4})",
            r"(\d{1,2} \w+ \d{4})",
        ]
        for pat in patterns:
            match = re.search(pat, snippet)
            if match:
                return match.group(1)
        return ""
