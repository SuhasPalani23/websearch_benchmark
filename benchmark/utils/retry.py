"""
Simple retry with exponential backoff for HTTP calls.

Used by retrievers and Perplexity model which use raw `requests`
(Anthropic/OpenAI SDKs have their own built-in retry).
"""
from __future__ import annotations

import time
from functools import wraps
from typing import Callable, TypeVar

from benchmark.utils.logger import get_logger

logger = get_logger(__name__)

T = TypeVar("T")


def retry_on_rate_limit(
    max_retries: int = 3,
    base_delay: float = 2.0,
    max_delay: float = 60.0,
    retryable_status_codes: tuple[int, ...] = (429, 500, 502, 503, 529),
):
    """
    Decorator that retries a function on HTTP rate-limit or transient errors.

    Works with functions that:
    - Raise requests.HTTPError (from resp.raise_for_status())
    - Raise any exception with a status_code attribute

    Uses exponential backoff: delay = base_delay * 2^attempt, capped at max_delay.
    Respects Retry-After header if present.
    """
    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @wraps(func)
        def wrapper(*args, **kwargs) -> T:
            last_exc = None
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except Exception as exc:
                    last_exc = exc
                    status = _extract_status(exc)

                    if status not in retryable_status_codes or attempt == max_retries:
                        raise

                    delay = min(base_delay * (2 ** attempt), max_delay)

                    # Check for Retry-After header
                    retry_after = _extract_retry_after(exc)
                    if retry_after and retry_after > 0:
                        delay = min(retry_after, max_delay)

                    logger.warning(
                        "retry_on_rate_limit: %s returned %s, retrying in %.1fs (attempt %d/%d)",
                        func.__qualname__, status, delay, attempt + 1, max_retries,
                    )
                    time.sleep(delay)

            raise last_exc  # type: ignore[misc]
        return wrapper
    return decorator


def _extract_status(exc: Exception) -> int:
    """Try to extract HTTP status code from various exception types."""
    # requests.HTTPError
    if hasattr(exc, "response") and hasattr(exc.response, "status_code"):
        return exc.response.status_code
    # Generic status_code attribute
    if hasattr(exc, "status_code"):
        return exc.status_code
    # Check string representation for common patterns
    msg = str(exc)
    if "429" in msg:
        return 429
    if "529" in msg:
        return 529
    if "503" in msg:
        return 503
    return 0


def _extract_retry_after(exc: Exception) -> float | None:
    """Try to extract Retry-After header value from exception."""
    try:
        if hasattr(exc, "response") and hasattr(exc.response, "headers"):
            val = exc.response.headers.get("Retry-After")
            if val:
                return float(val)
    except (TypeError, ValueError):
        pass
    return None


# ── Convenience wrappers for retrievers ────────────────────────────────────

@retry_on_rate_limit(max_retries=3, base_delay=3.0)
def http_get_with_retry(url: str, **kwargs) -> requests.Response:
    """requests.get() with automatic retry on 429/5xx."""
    import requests as _req
    resp = _req.get(url, **kwargs)
    resp.raise_for_status()
    return resp


@retry_on_rate_limit(max_retries=3, base_delay=3.0)
def http_post_with_retry(url: str, **kwargs) -> requests.Response:
    """requests.post() with automatic retry on 429/5xx."""
    import requests as _req
    resp = _req.post(url, **kwargs)
    resp.raise_for_status()
    return resp
