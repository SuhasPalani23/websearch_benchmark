"""
Google Gemini LLM client.
Uses the current google-genai SDK (replaces deprecated google-generativeai).
"""
from __future__ import annotations

from benchmark.config import GEMINI_API_KEY
from benchmark.models.base import BaseLLMModel, LLMResponse
from benchmark.utils.logger import get_logger

logger = get_logger(__name__)


class GeminiModel(BaseLLMModel):
    provider = "gemini"

    def __init__(self, model_name: str) -> None:
        super().__init__(model_name)
        if not GEMINI_API_KEY:
            raise ValueError("GEMINI_API_KEY not set")
        try:
            from google import genai
            self._client = genai.Client(api_key=GEMINI_API_KEY)
            self._genai = genai
        except ImportError:
            # Fall back to legacy package if new one not installed
            try:
                import google.generativeai as genai_legacy
                genai_legacy.configure(api_key=GEMINI_API_KEY)
                self._client = None
                self._legacy_model = genai_legacy.GenerativeModel(model_name)
                self._genai_legacy = genai_legacy
                self._genai = None
                logger.warning(
                    "GeminiModel: using deprecated google-generativeai. "
                    "Run: pip install google-genai"
                )
            except ImportError as exc:
                raise ImportError(
                    "Install google-genai: pip install google-genai"
                ) from exc

    def generate(self, prompt: str, system: str | None = None) -> LLMResponse:
        import time as _time
        max_retries = 3
        for attempt in range(max_retries + 1):
            try:
                if self._genai is not None:
                    return self._generate_new_sdk(prompt, system)
                return self._generate_legacy_sdk(prompt, system)
            except Exception as exc:
                err = str(exc)
                # Retry on rate limit (429) with exponential backoff
                if ("429" in err or "RESOURCE_EXHAUSTED" in err) and attempt < max_retries:
                    delay = 15 * (2 ** attempt)  # 15s, 30s, 60s
                    logger.warning(
                        "GeminiModel(%s): rate limited, retrying in %ds (attempt %d/%d)",
                        self.model_name, delay, attempt + 1, max_retries,
                    )
                    _time.sleep(delay)
                    continue
                logger.error("GeminiModel(%s) error: %s", self.model_name, exc)
                return self._error_response(err)
        return self._error_response("max retries exceeded")

    def _generate_new_sdk(self, prompt: str, system: str | None) -> LLMResponse:
        from google.genai import types

        contents = []
        if system:
            contents.append(types.Content(role="user", parts=[types.Part(text=system)]))
            contents.append(types.Content(role="model", parts=[types.Part(text="Understood.")]))
        contents.append(types.Content(role="user", parts=[types.Part(text=prompt)]))

        response = self._client.models.generate_content(
            model=self.model_name,
            contents=contents,
            config=types.GenerateContentConfig(
                max_output_tokens=4096,
                temperature=0.2,
            ),
        )
        text = response.text or ""
        usage = getattr(response, "usage_metadata", None)
        inp = getattr(usage, "prompt_token_count", 0) or 0
        out = getattr(usage, "candidates_token_count", 0) or 0
        return LLMResponse(
            content=text,
            model=self.model_name,
            provider=self.provider,
            tokens={"input": inp, "output": out, "total": inp + out},
            error=None,
        )

    def _generate_legacy_sdk(self, prompt: str, system: str | None) -> LLMResponse:
        full_prompt = f"{system}\n\n{prompt}" if system else prompt
        response = self._legacy_model.generate_content(
            full_prompt,
            generation_config=self._genai_legacy.types.GenerationConfig(
                max_output_tokens=4096,
                temperature=0.2,
            ),
        )
        text = response.text or ""
        usage_meta = getattr(response, "usage_metadata", None)
        inp = getattr(usage_meta, "prompt_token_count", 0) or 0 if usage_meta else 0
        out = getattr(usage_meta, "candidates_token_count", 0) or 0 if usage_meta else 0
        return LLMResponse(
            content=text,
            model=self.model_name,
            provider=self.provider,
            tokens={"input": inp, "output": out, "total": inp + out},
            error=None,
        )
