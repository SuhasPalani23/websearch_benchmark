"""
Central configuration for the Web Search Benchmark system.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Load .env
# ---------------------------------------------------------------------------
load_dotenv()

# ---------------------------------------------------------------------------
# Directory layout
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).parent.parent
CACHE_DIR = str(BASE_DIR / "cache")
REPORTS_DIR = str(BASE_DIR / "reports")
LOGS_DIR = str(BASE_DIR / "logs")

# Ensure directories exist at import time
for _d in (CACHE_DIR, REPORTS_DIR, LOGS_DIR):
    os.makedirs(_d, exist_ok=True)

# ---------------------------------------------------------------------------
# Benchmark parameters
# ---------------------------------------------------------------------------
TOPICS: list[str] = ["geopolitics", "sports", "technology"]

SEARCH_APIS: list[str] = [
    "sonar",
    "brave",
    "tavily",
    "serpapi",
    "openai",
]

MODELS: dict[str, list[str]] = {
    "openai": [
        "o3-mini",
        "o4-mini",
        "gpt-5",
        "gpt-5-mini",
        "gpt-5-nano",
        "gpt-4.1",
        "gpt-4.1-mini",
    ],
    # "anthropic": [
    #     "claude-opus-4-6",
    #     "claude-sonnet-4-6",
    #     "claude-opus-4-5",
    #     "claude-sonnet-4-5",
    #     "claude-opus-4-1",
    #     "claude-haiku-4-5-20251001",
    # ],
    "gemini": [
        "gemini-2.5-flash",
    ],
}

EMBEDDING_MODELS: dict[str, str] = {
    # Local (sentence-transformers) — free, fast
    "all-MiniLM-L6-v2":   "sentence-transformers",
    "bge-base-en-v1.5":   "sentence-transformers",
    # OpenAI API — paid
    "text-embedding-3-small": "openai",
    "text-embedding-3-large": "openai",
    # Google API
    "gemini-embedding-001":       "google",
    "gemini-embedding-2-preview": "google",
}

EMBEDDING_COST_PER_1K_TOKENS: dict[str, float] = {
    "all-MiniLM-L6-v2":          0.0,
    "bge-base-en-v1.5":          0.0,
    "text-embedding-3-small":    0.00002,
    "text-embedding-3-large":    0.00013,
    "gemini-embedding-001":      0.000025,
    "gemini-embedding-2-preview": 0.000025,
}

MAX_RESULTS_PER_QUERY: int = 3
NUM_ITERATIONS: int = 3
API_TIMEOUT: int = 30

# ---------------------------------------------------------------------------
# Approximate cost per 1 000 tokens (USD) – input / output averaged
# ---------------------------------------------------------------------------
COST_PER_1K_TOKENS: dict[str, float] = {
    # OpenAI
    "o3-mini":      0.0011,
    "o4-mini":      0.0011,
    "gpt-5":        0.025,
    "gpt-5-mini":   0.003,
    "gpt-5-nano":   0.0005,
    "gpt-4.1":      0.008,
    "gpt-4.1-mini": 0.002,
    # Anthropic
    "claude-opus-4-6":         0.025,
    "claude-sonnet-4-6":       0.003,
    "claude-opus-4-5":         0.020,
    "claude-sonnet-4-5":       0.003,
    "claude-opus-4-1":         0.018,
    "claude-haiku-4-5-20251001": 0.00025,
    # Gemini
    "gemini-2.5-flash": 0.0005,
    # "gemini-2.5-pro":   0.007,
    # Perplexity
    "sonar":               0.001,
}

# ---------------------------------------------------------------------------
# API keys (resolved from env at import time)
# ---------------------------------------------------------------------------
OPENAI_API_KEY:      str | None = os.getenv("OPENAI_API_KEY")
ANTHROPIC_API_KEY:   str | None = os.getenv("ANTHROPIC_API_KEY")
GEMINI_API_KEY:      str | None = os.getenv("GEMINI_API_KEY")
PERPLEXITY_API_KEY:  str | None = os.getenv("PERPLEXITY_API_KEY")
BRAVE_API_KEY:       str | None = os.getenv("BRAVE_API_KEY")
TAVILY_API_KEY:      str | None = os.getenv("TAVILY_API_KEY")
SERPAPI_API_KEY:     str | None = os.getenv("SERPAPI_API_KEY")

# ---------------------------------------------------------------------------
# Runtime tunables (can be overridden via env)
# ---------------------------------------------------------------------------
CACHE_TTL_HOURS:        int = int(os.getenv("CACHE_TTL_HOURS", "24"))
MAX_CONCURRENT_MODELS:  int = int(os.getenv("MAX_CONCURRENT_MODELS", "5"))
LOG_LEVEL:              str = os.getenv("LOG_LEVEL", "INFO")
