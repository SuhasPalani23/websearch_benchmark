"""
Performance and cost tracking for LLM calls.
"""
from __future__ import annotations

import functools
import time
from collections import defaultdict
from contextlib import contextmanager
from typing import Any, Callable

from benchmark.config import COST_PER_1K_TOKENS
from benchmark.utils.logger import get_logger

logger = get_logger(__name__)


class MetricsTracker:
    """Thread-safe (enough for this use case) metrics aggregator."""

    def __init__(self) -> None:
        # { model: [{"latency_ms": float, "tokens": int, "cost_usd": float}, ...] }
        self._records: dict[str, list[dict]] = defaultdict(list)

    @contextmanager
    def track_call(self, model: str, provider: str = ""):
        """Context manager that measures latency; caller fills in token counts."""
        record: dict[str, Any] = {
            "model": model,
            "provider": provider,
            "latency_ms": 0.0,
            "tokens": 0,
            "cost_usd": 0.0,
            "error": None,
        }
        start = time.perf_counter()
        try:
            yield record
        except Exception as exc:
            record["error"] = str(exc)
            raise
        finally:
            record["latency_ms"] = (time.perf_counter() - start) * 1000
            # Compute cost if tokens were filled in by the caller
            tokens = record.get("tokens", 0)
            if tokens:
                rate = COST_PER_1K_TOKENS.get(model, 0.002)
                record["cost_usd"] = (tokens / 1000) * rate
            self._records[model].append(record)
            logger.debug(
                "track_call | model=%s latency=%.0fms tokens=%d cost=$%.5f err=%s",
                model,
                record["latency_ms"],
                tokens,
                record["cost_usd"],
                record["error"],
            )

    def record(self, model: str, provider: str, latency_ms: float, tokens: int) -> None:
        """Manually record a completed call."""
        rate = COST_PER_1K_TOKENS.get(model, 0.002)
        cost = (tokens / 1000) * rate
        self._records[model].append(
            {
                "model": model,
                "provider": provider,
                "latency_ms": latency_ms,
                "tokens": tokens,
                "cost_usd": cost,
                "error": None,
            }
        )

    def get_summary(self) -> dict[str, dict]:
        """Return per-model aggregated statistics."""
        summary: dict[str, dict] = {}
        for model, records in self._records.items():
            if not records:
                continue
            latencies = [r["latency_ms"] for r in records]
            tokens_list = [r["tokens"] for r in records]
            costs = [r["cost_usd"] for r in records]
            errors = [r for r in records if r.get("error")]
            summary[model] = {
                "calls": len(records),
                "avg_latency_ms": sum(latencies) / len(latencies),
                "min_latency_ms": min(latencies),
                "max_latency_ms": max(latencies),
                "total_tokens": sum(tokens_list),
                "total_cost_usd": sum(costs),
                "error_rate": len(errors) / len(records),
            }
        return summary

    def reset(self) -> None:
        self._records.clear()


# Module-level singleton
_tracker = MetricsTracker()


def get_tracker() -> MetricsTracker:
    return _tracker


def timeit(func: Callable) -> Callable:
    """Decorator that logs function execution time."""

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        try:
            result = func(*args, **kwargs)
            elapsed = (time.perf_counter() - start) * 1000
            logger.debug("%s completed in %.0f ms", func.__qualname__, elapsed)
            return result
        except Exception:
            elapsed = (time.perf_counter() - start) * 1000
            logger.debug("%s failed after %.0f ms", func.__qualname__, elapsed)
            raise

    return wrapper
