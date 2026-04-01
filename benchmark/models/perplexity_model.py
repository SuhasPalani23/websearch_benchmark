"""
Perplexity reasoning model client.
"""
from __future__ import annotations

import requests

from benchmark.config import API_TIMEOUT, PERPLEXITY_API_KEY
from benchmark.models.base import BaseLLMModel, LLMResponse
from benchmark.utils.logger import get_logger
from benchmark.utils.retry import retry_on_rate_limit

logger = get_logger(__name__)

_API_URL = "https://api.perplexity.ai/chat/completions"


class PerplexityModel(BaseLLMModel):
    provider = "perplexity"

    def __init__(self, model_name: str) -> None:
        super().__init__(model_name)
        if not PERPLEXITY_API_KEY:
            raise ValueError("PERPLEXITY_API_KEY not set")

    def generate(self, prompt: str, system: str | None = None) -> LLMResponse:
        try:
            messages = []
            if system:
                messages.append({"role": "system", "content": system})
            messages.append({"role": "user", "content": prompt})

            timeout = API_TIMEOUT * 4 if "deep" in self.model_name else API_TIMEOUT * 2

            payload = {
                "model": self.model_name,
                "messages": messages,
                "max_tokens": 4096,
            }
            data = self._post(payload, timeout)

            content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
            usage = data.get("usage", {})
            tokens = {
                "input": usage.get("prompt_tokens", 0),
                "output": usage.get("completion_tokens", 0),
                "total": usage.get("total_tokens", 0),
            }
            return LLMResponse(
                content=content,
                model=self.model_name,
                provider=self.provider,
                tokens=tokens,
                error=None,
            )
        except Exception as exc:
            logger.error("PerplexityModel(%s) error: %s", self.model_name, exc)
            return self._error_response(str(exc))

    @staticmethod
    @retry_on_rate_limit(max_retries=3, base_delay=5.0)
    def _post(payload: dict, timeout: int) -> dict:
        headers = {
            "Authorization": f"Bearer {PERPLEXITY_API_KEY}",
            "Content-Type": "application/json",
        }
        resp = requests.post(_API_URL, headers=headers, json=payload, timeout=timeout)
        resp.raise_for_status()
        return resp.json()
