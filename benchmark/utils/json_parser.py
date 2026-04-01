"""
Robust JSON extraction from LLM responses.

LLMs frequently return JSON wrapped in markdown fences, preceded by
preamble text ("Here is my analysis:"), or with trailing commas.
This module handles all those cases.
"""
from __future__ import annotations

import json
import re

from benchmark.utils.logger import get_logger

logger = get_logger(__name__)


def extract_json(text: str, caller: str = "") -> dict | None:
    """
    Try multiple strategies to extract a JSON object from LLM output.

    Returns the parsed dict, or None if all strategies fail.
    """
    # 1. Strip markdown fences and try full text
    stripped = re.sub(r"```(?:json|JSON)?\s*", "", text).strip().rstrip("`")
    result = _try_parse(stripped)
    if result:
        return result

    # 2. Extract the outermost { ... } block (skips preamble/postamble text)
    brace_start = stripped.find("{")
    if brace_start != -1:
        depth = 0
        for i in range(brace_start, len(stripped)):
            if stripped[i] == "{":
                depth += 1
            elif stripped[i] == "}":
                depth -= 1
                if depth == 0:
                    result = _try_parse(stripped[brace_start : i + 1])
                    if result:
                        return result
                    break

    # 3. Fix trailing commas before } or ]
    cleaned = re.sub(r",\s*([}\]])", r"\1", stripped)
    result = _try_parse(cleaned)
    if result:
        return result

    if caller:
        logger.warning("%s: all JSON parse strategies failed", caller)
    return None


def _try_parse(text: str) -> dict | None:
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            return data
    except (json.JSONDecodeError, ValueError):
        pass
    return None
