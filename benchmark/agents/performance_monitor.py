"""
Agent 8 – Performance & Cost Monitor.

Aggregates latency, token, and cost metrics from the MetricsTracker.
"""
from __future__ import annotations

from benchmark.utils.logger import get_logger
from benchmark.utils.metrics import get_tracker

logger = get_logger(__name__)


class PerformanceMonitor:
    def get_report(self) -> dict:
        """Return per-model performance metrics."""
        tracker = get_tracker()
        summary = tracker.get_summary()

        report: dict = {}
        for model, stats in summary.items():
            report[model] = {
                "model": model,
                "calls": stats["calls"],
                "avg_latency_ms": round(stats["avg_latency_ms"], 1),
                "min_latency_ms": round(stats["min_latency_ms"], 1),
                "max_latency_ms": round(stats["max_latency_ms"], 1),
                "total_tokens": stats["total_tokens"],
                "total_cost_usd": round(stats["total_cost_usd"], 5),
                "cost_per_call_usd": round(stats["total_cost_usd"] / max(stats["calls"], 1), 5),
                "error_rate": round(stats["error_rate"], 3),
            }

        # Sort by total_cost_usd ascending (cheapest first)
        sorted_report = dict(sorted(report.items(), key=lambda x: x[1]["total_cost_usd"]))
        logger.info("PerformanceMonitor: collected metrics for %d models", len(sorted_report))
        return sorted_report
