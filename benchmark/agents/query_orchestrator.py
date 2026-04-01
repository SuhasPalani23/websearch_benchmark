"""
Agent 1 – Query Orchestrator.

Generates 5 diverse, freshness-focused search queries per topic for each
search API. Uses Claude Haiku as the generator with a rule-based fallback.

LOOPHOLE FIX: _parse_json now formats fallback templates with the actual topic
so `{topic}` never reaches the search APIs as a literal string.
"""
from __future__ import annotations

import json
import re
from datetime import datetime

from benchmark.config import SEARCH_APIS
from benchmark.utils.logger import get_logger

logger = get_logger(__name__)

_SYSTEM = "You are a search query expert. Respond ONLY with valid JSON."

_PROMPT_TEMPLATE = """
Generate 5 diverse, freshness-focused search queries for the topic below.
Tailor phrasing to each API style:
- sonar: conversational question ("What are the latest...")
- sonar-pro: detailed natural language question
- sonar-deep-research: comprehensive research question
- brave: short keyword phrases (2-5 words)
- tavily: full natural language question
- serpapi: concise Google-style keywords
- openai: clear full sentence

Topic: {topic}
Current Date: {date}

Respond with this exact JSON structure (no markdown, no extra keys):
{{
  "topic": "{topic}",
  "queries": {{
    "sonar": [],
    "sonar-pro": [],
    "sonar-deep-research": [],
    "brave": [],
    "tavily": [],
    "serpapi": [],
    "openai": []
  }}
}}
"""

_FALLBACK_TEMPLATES = [
    "{topic} latest news 2026",
    "breaking {topic} developments today",
    "recent {topic} updates this week",
    "{topic} current events 2026",
    "top {topic} stories right now",
]


class QueryOrchestrator:
    def __init__(self) -> None:
        self._model = None
        try:
            from benchmark.models.openai_model import OpenAIModel
            self._model = OpenAIModel("gpt-4.1-mini")
        except Exception as exc:
            logger.warning("QueryOrchestrator: Claude unavailable (%s), using fallback", exc)

    def generate(self, topic: str) -> dict:
        """Return structured queries dict for *topic*."""
        if self._model:
            result = self._llm_generate(topic)
            if result:
                return result
        return self._fallback_generate(topic)

    def _llm_generate(self, topic: str) -> dict | None:
        date_str = datetime.utcnow().strftime("%Y-%m-%d")
        prompt = _PROMPT_TEMPLATE.format(topic=topic, date=date_str)
        resp = self._model.generate(prompt, system=_SYSTEM)
        if resp["error"]:
            logger.warning("QueryOrchestrator LLM error: %s", resp["error"])
            return None
        return self._parse_json(resp["content"], topic)

    def _parse_json(self, text: str, topic: str) -> dict | None:
        text = re.sub(r"```(?:json)?", "", text).strip()
        try:
            data = json.loads(text)
            queries = data.get("queries", {})
            # Fill any missing API keys with formatted fallback templates
            # IMPORTANT: apply .format(topic=topic) so {topic} is never literal
            for api in SEARCH_APIS:
                if api not in queries or not isinstance(queries[api], list) or not queries[api]:
                    queries[api] = [t.format(topic=topic) for t in _FALLBACK_TEMPLATES]
            data["queries"] = queries
            data["topic"] = topic
            return data
        except json.JSONDecodeError:
            logger.warning("QueryOrchestrator: JSON parse failed for '%s', using fallback", topic)
            return None

    def _fallback_generate(self, topic: str) -> dict:
        queries = {
            api: [t.format(topic=topic) for t in _FALLBACK_TEMPLATES]
            for api in SEARCH_APIS
        }
        return {"topic": topic, "queries": queries}
