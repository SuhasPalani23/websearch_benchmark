"""
Multi-backend embedding system for deduplication and benchmark comparison.

Supports:
  - Local: sentence-transformers (MiniLM-L6-v2, BGE-base-en-v1.5)
  - OpenAI API: text-embedding-3-small, text-embedding-3-large
  - Google API: text-embedding-005, gemini-embedding-001
"""
from __future__ import annotations

import re
import time
from urllib.parse import urlparse

import numpy as np

from benchmark.config import (
    EMBEDDING_COST_PER_1K_TOKENS,
    EMBEDDING_MODELS,
    GEMINI_API_KEY,
    OPENAI_API_KEY,
)
from benchmark.utils.logger import get_logger

logger = get_logger(__name__)


# ── Backend clients ────────────────────────────────────────────────────────

class _BaseEmbedder:
    name: str = ""
    backend: str = ""

    def embed(self, texts: list[str]) -> np.ndarray | None:
        raise NotImplementedError

    def available(self) -> bool:
        return True


class _SentenceTransformerEmbedder(_BaseEmbedder):
    backend = "sentence-transformers"

    _HF_NAMES = {
        "all-MiniLM-L6-v2": "sentence-transformers/all-MiniLM-L6-v2",
        "bge-base-en-v1.5":  "BAAI/bge-base-en-v1.5",
    }

    def __init__(self, model_name: str) -> None:
        self.name = model_name
        self._model = None
        try:
            from sentence_transformers import SentenceTransformer
            hf_name = self._HF_NAMES.get(model_name, model_name)
            self._model = SentenceTransformer(hf_name)
            logger.info("Loaded local embedder: %s", hf_name)
        except Exception as exc:
            logger.warning("SentenceTransformer(%s) unavailable: %s", model_name, exc)

    def available(self) -> bool:
        return self._model is not None

    def embed(self, texts: list[str]) -> np.ndarray | None:
        if self._model is None or not texts:
            return None
        return self._model.encode(texts, show_progress_bar=False, normalize_embeddings=True)


class _OpenAIEmbedder(_BaseEmbedder):
    backend = "openai"

    def __init__(self, model_name: str) -> None:
        self.name = model_name
        self._client = None
        if OPENAI_API_KEY:
            try:
                from openai import OpenAI
                self._client = OpenAI(api_key=OPENAI_API_KEY)
            except ImportError:
                logger.warning("OpenAI embedder: openai package not installed")
        else:
            logger.warning("OpenAI embedder(%s): OPENAI_API_KEY not set", model_name)

    def available(self) -> bool:
        return self._client is not None

    def embed(self, texts: list[str]) -> np.ndarray | None:
        if self._client is None or not texts:
            return None
        try:
            resp = self._client.embeddings.create(model=self.name, input=texts)
            vecs = [d.embedding for d in resp.data]
            arr = np.array(vecs, dtype=np.float32)
            # Normalize
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            norms[norms == 0] = 1
            return arr / norms
        except Exception as exc:
            logger.warning("OpenAI embedder(%s) error: %s", self.name, exc)
            return None


class _GoogleEmbedder(_BaseEmbedder):
    backend = "google"

    def __init__(self, model_name: str) -> None:
        self.name = model_name
        self._client = None
        if GEMINI_API_KEY:
            try:
                from google import genai
                self._client = genai.Client(api_key=GEMINI_API_KEY)
            except ImportError:
                try:
                    import google.generativeai as genai_legacy
                    genai_legacy.configure(api_key=GEMINI_API_KEY)
                    self._client = genai_legacy
                except ImportError:
                    logger.warning("Google embedder: google-genai not installed")
        else:
            logger.warning("Google embedder(%s): GEMINI_API_KEY not set", model_name)

    def available(self) -> bool:
        return self._client is not None

    _BATCH_LIMIT = 100  # Google API max per batch

    def embed(self, texts: list[str]) -> np.ndarray | None:
        if self._client is None or not texts:
            return None
        try:
            if hasattr(self._client, "models"):
                # New google-genai SDK — chunk into batches of 100
                all_vecs = []
                for i in range(0, len(texts), self._BATCH_LIMIT):
                    batch = texts[i : i + self._BATCH_LIMIT]
                    result = self._client.models.embed_content(
                        model=self.name,
                        contents=batch,
                    )
                    all_vecs.extend(e.values for e in result.embeddings)
                vecs = all_vecs
            else:
                # Legacy SDK
                result = self._client.embed_content(
                    model=f"models/{self.name}",
                    content=texts,
                    task_type="SEMANTIC_SIMILARITY",
                )
                vecs = result["embedding"] if isinstance(result["embedding"][0], list) else [result["embedding"]]

            arr = np.array(vecs, dtype=np.float32)
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            norms[norms == 0] = 1
            return arr / norms
        except Exception as exc:
            logger.warning("Google embedder(%s) error: %s", self.name, exc)
            return None


# ── Factory ────────────────────────────────────────────────────────────────

_BACKEND_MAP = {
    "sentence-transformers": _SentenceTransformerEmbedder,
    "openai": _OpenAIEmbedder,
    "google": _GoogleEmbedder,
}

_instances: dict[str, _BaseEmbedder] = {}


def get_embedder(model_name: str) -> _BaseEmbedder | None:
    """Get or create an embedder instance by model name."""
    if model_name in _instances:
        return _instances[model_name]

    backend = EMBEDDING_MODELS.get(model_name)
    if backend is None:
        logger.warning("Unknown embedding model: %s", model_name)
        return None

    cls = _BACKEND_MAP.get(backend)
    if cls is None:
        return None

    instance = cls(model_name)
    _instances[model_name] = instance
    return instance


def get_all_embedders() -> list[_BaseEmbedder]:
    """Return instances for all configured embedding models."""
    embedders = []
    for name in EMBEDDING_MODELS:
        emb = get_embedder(name)
        if emb and emb.available():
            embedders.append(emb)
    return embedders


# ── Deduplication ──────────────────────────────────────────────────────────

def deduplicate(
    results: list[dict],
    embedder: _BaseEmbedder | None = None,
    threshold: float = 0.85,
) -> list[dict]:
    """
    Remove near-duplicate results using embedding cosine similarity.
    Falls back to URL/title-based dedup when embeddings unavailable.
    """
    if not results:
        return results

    if embedder is None:
        embedder = get_embedder("all-MiniLM-L6-v2")

    if embedder and embedder.available():
        texts = [f"{r.get('title','')} {r.get('snippet','')}" for r in results]
        embeddings = embedder.embed(texts)
        if embeddings is not None:
            keep: list[int] = []
            for i in range(len(results)):
                is_dup = False
                for j in keep:
                    sim = float(np.dot(embeddings[i], embeddings[j]))
                    if sim >= threshold:
                        is_dup = True
                        break
                if not is_dup:
                    keep.append(i)
            return [results[i] for i in keep]

    return _url_dedup(results)


def _url_dedup(results: list[dict]) -> list[dict]:
    seen_urls: set[str] = set()
    seen_titles: set[str] = set()
    unique: list[dict] = []
    for r in results:
        url = r.get("url", "").strip().rstrip("/")
        title_key = re.sub(r"\W+", "", r.get("title", "").lower())[:50]
        if url and url in seen_urls:
            continue
        if title_key and title_key in seen_titles:
            continue
        seen_urls.add(url)
        seen_titles.add(title_key)
        unique.append(r)
    return unique


# ── Benchmark comparison ───────────────────────────────────────────────────

def compare_embeddings(articles: list[dict], threshold: float = 0.85) -> dict:
    """
    Run all embedding models against the same article set and compare
    dedup results, similarity distributions, and latency.

    Returns:
        dict[model_name → {articles_kept, avg_similarity, latency_ms, cost_usd, ...}]
    """
    texts = [f"{a.get('title','')} {a.get('snippet','')}" for a in articles]
    if not texts:
        return {}

    results: dict[str, dict] = {}
    embedders = get_all_embedders()

    for emb in embedders:
        t0 = time.perf_counter()
        vecs = emb.embed(texts)
        latency_ms = (time.perf_counter() - t0) * 1000

        if vecs is None:
            results[emb.name] = {
                "available": False,
                "error": "embedding failed",
            }
            continue

        # Compute pairwise similarities
        sim_matrix = vecs @ vecs.T
        n = len(texts)
        upper_tri = []
        for i in range(n):
            for j in range(i + 1, n):
                upper_tri.append(float(sim_matrix[i, j]))

        # Run dedup
        keep: list[int] = []
        for i in range(n):
            is_dup = False
            for j in keep:
                if float(sim_matrix[i, j]) >= threshold:
                    is_dup = True
                    break
            if not is_dup:
                keep.append(i)

        # Estimate cost
        approx_tokens = sum(len(t.split()) * 1.3 for t in texts)
        cost_rate = EMBEDDING_COST_PER_1K_TOKENS.get(emb.name, 0.0)
        cost = (approx_tokens / 1000) * cost_rate

        results[emb.name] = {
            "available": True,
            "backend": emb.backend,
            "articles_input": n,
            "articles_kept": len(keep),
            "articles_removed": n - len(keep),
            "dedup_ratio": round((n - len(keep)) / max(n, 1) * 100, 1),
            "avg_similarity": round(sum(upper_tri) / max(len(upper_tri), 1), 4) if upper_tri else 0,
            "max_similarity": round(max(upper_tri), 4) if upper_tri else 0,
            "min_similarity": round(min(upper_tri), 4) if upper_tri else 0,
            "pairs_above_threshold": sum(1 for s in upper_tri if s >= threshold),
            "latency_ms": round(latency_ms, 1),
            "cost_usd": round(cost, 6),
            "embedding_dim": vecs.shape[1],
        }
        logger.info(
            "EmbeddingBenchmark: %s → kept %d/%d (%.1f%% dedup) in %.0fms",
            emb.name, len(keep), n, results[emb.name]["dedup_ratio"], latency_ms,
        )

    return results


# ── Legacy Embedder class (backward compat) ────────────────────────────────

class Embedder:
    """Backward-compatible wrapper. Use get_embedder() for new code."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        # Map old full name to short name
        short = model_name.split("/")[-1]
        self._emb = get_embedder(short) or get_embedder("all-MiniLM-L6-v2")

    def embed(self, texts: list[str]):
        if self._emb:
            return self._emb.embed(texts)
        return None

    def deduplicate(self, results: list[dict], threshold: float = 0.85) -> list[dict]:
        return deduplicate(results, self._emb, threshold)
