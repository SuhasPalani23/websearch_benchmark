"""
benchmark.models – LLM provider clients.
"""
from __future__ import annotations

from .anthropic_model import AnthropicModel
from .base import BaseLLMModel, LLMResponse
from .gemini_model import GeminiModel
from .openai_model import OpenAIModel
from .perplexity_model import PerplexityModel

__all__ = [
    "BaseLLMModel",
    "LLMResponse",
    "AnthropicModel",
    "GeminiModel",
    "OpenAIModel",
    "PerplexityModel",
]

MODEL_REGISTRY: dict[str, BaseLLMModel] = {}


def get_model(model_name: str) -> BaseLLMModel | None:
    """Return a cached model instance for *model_name*, or None if unavailable."""
    if model_name in MODEL_REGISTRY:
        return MODEL_REGISTRY[model_name]

    from benchmark.config import MODELS

    for provider, names in MODELS.items():
        if model_name in names:
            try:
                if provider == "openai":
                    instance: BaseLLMModel = OpenAIModel(model_name)
                elif provider == "anthropic":
                    instance = AnthropicModel(model_name)
                elif provider == "gemini":
                    instance = GeminiModel(model_name)
                elif provider == "perplexity":
                    instance = PerplexityModel(model_name)
                else:
                    return None
                MODEL_REGISTRY[model_name] = instance
                return instance
            except Exception:
                return None
    return None
