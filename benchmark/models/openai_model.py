"""
OpenAI LLM client.
"""
from __future__ import annotations

from benchmark.config import OPENAI_API_KEY
from benchmark.models.base import BaseLLMModel, LLMResponse
from benchmark.utils.logger import get_logger

logger = get_logger(__name__)


class OpenAIModel(BaseLLMModel):
    provider = "openai"

    def __init__(self, model_name: str) -> None:
        super().__init__(model_name)
        if not OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY not set")
        try:
            from openai import OpenAI
            self._client = OpenAI(api_key=OPENAI_API_KEY)
        except ImportError as exc:
            raise ImportError("openai package required: pip install openai") from exc

    def generate(self, prompt: str, system: str | None = None) -> LLMResponse:
        try:
            messages = []
            if system:
                messages.append({"role": "system", "content": system})
            messages.append({"role": "user", "content": prompt})

            kwargs: dict = {
                "model": self.model_name,
                "messages": messages,
                "max_completion_tokens": 4096,
            }

            # Force JSON output for models that support it.
            # o-series and gpt-5 family use extended thinking and don't support response_format.
            _no_json_mode = self.model_name.startswith("o") or self.model_name.startswith("gpt-5")
            if not _no_json_mode:
                kwargs["response_format"] = {"type": "json_object"}

            resp = self._client.chat.completions.create(**kwargs)
            usage = resp.usage
            tokens = {
                "input": usage.prompt_tokens if usage else 0,
                "output": usage.completion_tokens if usage else 0,
                "total": usage.total_tokens if usage else 0,
            }
            return LLMResponse(
                content=resp.choices[0].message.content or "",
                model=self.model_name,
                provider=self.provider,
                tokens=tokens,
                error=None,
            )
        except Exception as exc:
            logger.error("OpenAIModel(%s) error: %s", self.model_name, exc)
            return self._error_response(str(exc))
