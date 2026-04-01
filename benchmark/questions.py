"""
Question loader for the benchmark system.
"""
from __future__ import annotations

import json
import os
from typing import TypedDict

_DEFAULT_PATH = os.path.join(
    os.path.dirname(__file__), "questions", "benchmark_questions.json"
)


class Question(TypedDict):
    id: str
    topic: str
    question: str


def load_questions(path: str | None = None) -> list[Question]:
    fpath = path or _DEFAULT_PATH
    with open(fpath, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    return data["questions"]
