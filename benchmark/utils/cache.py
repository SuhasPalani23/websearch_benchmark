"""
JSON file-based cache with TTL expiry.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from typing import Any

from benchmark.config import CACHE_DIR, CACHE_TTL_HOURS
from benchmark.utils.logger import get_logger

logger = get_logger(__name__)


class CacheManager:
    """Simple key-value cache backed by JSON files on disk."""

    def __init__(self, cache_dir: str = CACHE_DIR, ttl_hours: int = CACHE_TTL_HOURS) -> None:
        self.cache_dir = cache_dir
        self.default_ttl_hours = ttl_hours
        os.makedirs(self.cache_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _key_to_path(self, key: str) -> str:
        hashed = hashlib.md5(key.encode("utf-8")).hexdigest()
        return os.path.join(self.cache_dir, f"{hashed}.json")

    def _load_entry(self, path: str) -> dict | None:
        try:
            with open(path, "r", encoding="utf-8") as fh:
                return json.load(fh)
        except (OSError, json.JSONDecodeError):
            return None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get(self, key: str) -> Any | None:
        """Return cached value for *key*, or None if missing / expired."""
        path = self._key_to_path(key)
        entry = self._load_entry(path)
        if entry is None:
            return None

        expires_at: float = entry.get("expires_at", 0)
        if time.time() > expires_at:
            logger.debug("Cache miss (expired): %s", key[:60])
            try:
                os.remove(path)
            except OSError:
                pass
            return None

        logger.debug("Cache hit: %s", key[:60])
        return entry.get("value")

    def set(self, key: str, value: Any, ttl_hours: int | None = None) -> None:
        """Store *value* under *key* with the given TTL (hours)."""
        ttl = ttl_hours if ttl_hours is not None else self.default_ttl_hours
        path = self._key_to_path(key)
        entry = {
            "key": key[:200],
            "value": value,
            "created_at": time.time(),
            "expires_at": time.time() + ttl * 3600,
        }
        try:
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(entry, fh, ensure_ascii=False, indent=2)
            logger.debug("Cache set: %s (TTL=%dh)", key[:60], ttl)
        except OSError as exc:
            logger.warning("Cache write failed: %s", exc)

    def clear(self) -> int:
        """Delete all cached entries. Returns the number of files removed."""
        removed = 0
        for fname in os.listdir(self.cache_dir):
            if fname.endswith(".json"):
                try:
                    os.remove(os.path.join(self.cache_dir, fname))
                    removed += 1
                except OSError:
                    pass
        logger.info("Cache cleared: %d entries removed", removed)
        return removed

    def clear_expired(self) -> int:
        """Remove only expired entries. Returns count removed."""
        removed = 0
        for fname in os.listdir(self.cache_dir):
            if not fname.endswith(".json"):
                continue
            path = os.path.join(self.cache_dir, fname)
            entry = self._load_entry(path)
            if entry is None or time.time() > entry.get("expires_at", 0):
                try:
                    os.remove(path)
                    removed += 1
                except OSError:
                    pass
        logger.debug("Expired cache entries removed: %d", removed)
        return removed
