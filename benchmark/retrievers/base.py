"""
Abstract base retriever – defines the contract for all search API clients.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TypedDict

from benchmark.utils.logger import get_logger

logger = get_logger(__name__)


class SearchResult(TypedDict):
    title: str
    url: str
    snippet: str
    published_date: str
    source: str  # which API produced this


class BaseRetriever(ABC):
    """All concrete retrievers must implement this interface."""

    name: str = "base"

    @abstractmethod
    def search(self, query: str, num_results: int = 3) -> list[SearchResult]:
        """
        Execute *query* and return up to *num_results* results.

        Never raises – returns an empty list on failure.
        """

    def _empty_result(self) -> SearchResult:
        return SearchResult(
            title="",
            url="",
            snippet="",
            published_date="",
            source=self.name,
        )
