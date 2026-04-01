"""
Abstract base LLM model.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TypedDict


class LLMResponse(TypedDict):
    content: str
    model: str
    provider: str
    tokens: dict  # {"input": int, "output": int, "total": int}
    error: str | None


class BaseLLMModel(ABC):
    provider: str = "base"

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name

    @abstractmethod
    def generate(self, prompt: str, system: str | None = None) -> LLMResponse:
        """
        Generate a completion for *prompt*.
        Never raises; errors are captured in LLMResponse["error"].
        """

    def _error_response(self, error: str) -> LLMResponse:
        return LLMResponse(
            content="",
            model=self.model_name,
            provider=self.provider,
            tokens={"input": 0, "output": 0, "total": 0},
            error=error,
        )
