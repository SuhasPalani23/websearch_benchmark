"""
benchmark.retrievers – search API clients.
"""
from __future__ import annotations

from .base import BaseRetriever
from .brave import BraveRetriever
from .openai_search import OpenAISearchRetriever
from .perplexity import PerplexityRetriever
from .serpapi import SerpAPIRetriever
from .tavily import TavilyRetriever

__all__ = [
    "BaseRetriever",
    "BraveRetriever",
    "OpenAISearchRetriever",
    "PerplexityRetriever",
    "SerpAPIRetriever",
    "TavilyRetriever",
]

# Each sonar variant is a separate retriever instance keyed by its model name.
# The retrieval_node in graph.py iterates SEARCH_APIS and looks up this map.
def _make_retriever_map() -> dict[str, BaseRetriever]:
    return {
        "sonar":               PerplexityRetriever("sonar"),
        "brave":               BraveRetriever(),
        "tavily":              TavilyRetriever(),
        "serpapi":             SerpAPIRetriever(),
        "openai":              OpenAISearchRetriever(),
    }

# Lazily built on first access so missing keys don't fail at import time
_RETRIEVER_INSTANCE_MAP: dict[str, BaseRetriever] | None = None


def get_retriever(api_name: str) -> BaseRetriever | None:
    global _RETRIEVER_INSTANCE_MAP
    if _RETRIEVER_INSTANCE_MAP is None:
        _RETRIEVER_INSTANCE_MAP = _make_retriever_map()
    return _RETRIEVER_INSTANCE_MAP.get(api_name)


# Legacy class map kept for backwards compat
RETRIEVER_MAP: dict[str, type[BaseRetriever]] = {
    "sonar":               PerplexityRetriever,
    "sonar-pro":           PerplexityRetriever,
    "sonar-deep-research": PerplexityRetriever,
    "brave":               BraveRetriever,
    "tavily":              TavilyRetriever,
    "serpapi":             SerpAPIRetriever,
    "openai":              OpenAISearchRetriever,
}
