"""
Structured logging setup for the benchmark system.
"""
from __future__ import annotations

import logging
import os
import sys
from logging.handlers import RotatingFileHandler

from benchmark.config import LOG_LEVEL, LOGS_DIR

_FORMATTER = logging.Formatter(
    fmt="%(asctime)s | %(levelname)-8s | %(name)-35s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

_LOG_FILE = os.path.join(LOGS_DIR, "benchmark.log")
_configured: bool = False


def _configure_root() -> None:
    """Configure handlers on the root logger exactly once."""
    global _configured
    if _configured:
        return

    os.makedirs(LOGS_DIR, exist_ok=True)

    root = logging.getLogger()
    numeric_level = getattr(logging, LOG_LEVEL.upper(), logging.INFO)
    root.setLevel(numeric_level)

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(numeric_level)
    console_handler.setFormatter(_FORMATTER)

    # Rotating file handler (10 MB × 5 files)
    file_handler = RotatingFileHandler(
        _LOG_FILE,
        maxBytes=10 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    file_handler.setLevel(logging.DEBUG)  # always verbose in file
    file_handler.setFormatter(_FORMATTER)

    root.addHandler(console_handler)
    root.addHandler(file_handler)

    # Quieten noisy third-party loggers
    for noisy in ("httpx", "httpcore", "urllib3", "openai._base_client"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _configured = True


def get_logger(name: str) -> logging.Logger:
    """Return a module-level logger, ensuring root is configured."""
    _configure_root()
    return logging.getLogger(name)
