"""
Anthropic (Claude) LLM client.
"""
from __future__ import annotations

from benchmark.config import ANTHROPIC_API_KEY
from benchmark.models.base import BaseLLMModel, LLMResponse
from benchmark.utils.logger import get_logger

logger = get_logger(__name__)


class AnthropicModel(BaseLLMModel):
    provider = "anthropic"

    def __init__(self, model_name: str) -> None:
        super().__init__(model_name)
        if not ANTHROPIC_API_KEY:
            raise ValueError("ANTHROPIC_API_KEY not set")
        try:
            import anthropic
            self._client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        except ImportError as exc:
            raise ImportError("anthropic package required: pip install anthropic") from exc

    # Once billing fails, stop all further Anthropic calls this run
    _billing_exhausted = False

    def generate(self, prompt: str, system: str | None = None) -> LLMResponse:
        if AnthropicModel._billing_exhausted:
            return self._error_response("Anthropic credits exhausted (skipping)")

        try:
            kwargs: dict = {
                "model": self.model_name,
                "max_tokens": 4096,
                "messages": [{"role": "user", "content": prompt}],
            }
            if system:
                kwargs["system"] = system

            resp = self._client.messages.create(**kwargs)
            usage = resp.usage
            tokens = {
                "input": usage.input_tokens if usage else 0,
                "output": usage.output_tokens if usage else 0,
                "total": (usage.input_tokens + usage.output_tokens) if usage else 0,
            }
            content = "".join(
                block.text for block in resp.content if hasattr(block, "text")
            )
            return LLMResponse(
                content=content,
                model=self.model_name,
                provider=self.provider,
                tokens=tokens,
                error=None,
            )
        except Exception as exc:
            err_msg = str(exc)
            # Detect billing/credit errors — stop all further Anthropic calls
            if "credit balance is too low" in err_msg or "billing" in err_msg.lower():
                AnthropicModel._billing_exhausted = True
                logger.error("AnthropicModel: credits exhausted — all Anthropic calls disabled for this run")
            else:
                logger.error("AnthropicModel(%s) error: %s", self.model_name, exc)
            return self._error_response(err_msg)
