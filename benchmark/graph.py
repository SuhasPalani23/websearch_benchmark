"""
LangGraph pipeline — Web Search Benchmark.

Flow:
  load_questions → retrieval (isolated per API) → embedding_benchmark
  → search_eval (every model scores search APIs) → answer (from merged results)
  → cross_eval (every model ranks others) → aggregate → report

This is a WEB SEARCH benchmark, not an LLM benchmark.
The goal: find the best (search API × LLM × embedding) configuration.
"""
from __future__ import annotations

from benchmark.utils.logger import get_logger

logger = get_logger(__name__)

try:
    from langgraph.graph import END, StateGraph
    _LANGGRAPH_AVAILABLE = True
except ImportError:
    _LANGGRAPH_AVAILABLE = False
    logger.warning("langgraph not installed – using sequential execution")


# ── Nodes ────────────────────────────────────────────────────────────────────

def load_questions_node(state: dict) -> dict:
    from benchmark.questions import load_questions
    state["questions"] = load_questions(state.get("questions_path"))
    logger.info("load_questions_node: loaded %d questions", len(state["questions"]))
    return state


def retrieval_node(state: dict) -> dict:
    """
    Retrieve per (question × search API) — keep results ISOLATED per API.
    Also create a merged+deduped set per question for the answer phase.
    """
    from benchmark.config import MAX_RESULTS_PER_QUERY, SEARCH_APIS
    from benchmark.embeddings.embedder import compare_embeddings, deduplicate
    from benchmark.retrievers import get_retriever
    from benchmark.utils.cache import CacheManager

    cache = CacheManager()

    # search_results[q_id][api] = [articles]  (isolated per API)
    search_results: dict[str, dict[str, list[dict]]] = {}
    # merged_results[q_id] = [deduped articles]  (for answering)
    merged_results: dict[str, list[dict]] = {}
    all_raw: list[dict] = []

    for question in state["questions"]:
        q_id = question["id"]
        q_text = question["question"]
        search_results[q_id] = {}
        all_q_articles: list[dict] = []

        for api in SEARCH_APIS:
            retriever = get_retriever(api)
            if retriever is None:
                search_results[q_id][api] = []
                continue

            cache_key = f"{api}::{q_id}"
            cached = cache.get(cache_key)
            if cached is not None:
                search_results[q_id][api] = cached
                all_q_articles.extend(cached)
                logger.info("retrieval_node [CACHE]: %s / %s", q_id, api)
                continue

            try:
                results = retriever.search(q_text, num_results=MAX_RESULTS_PER_QUERY)
                cache.set(cache_key, results)
                search_results[q_id][api] = results
                all_q_articles.extend(results)
                logger.info("retrieval_node: %s / %s → %d results", q_id, api, len(results))
            except Exception as exc:
                logger.error("retrieval_node: %s / %s error: %s", q_id, api, exc)
                search_results[q_id][api] = []

        all_raw.extend(all_q_articles)
        merged = deduplicate(all_q_articles)[:7]
        merged_results[q_id] = merged
        logger.info("retrieval_node: %s → %d unique from %d raw",
                     q_id, len(merged), len(all_q_articles))

    state["search_results"] = search_results
    state["merged_results"] = merged_results

    # Embedding benchmark on full article pool
    logger.info("retrieval_node: embedding benchmark on %d articles", len(all_raw))
    state["embedding_benchmark"] = compare_embeddings(all_raw)

    return state


def search_eval_node(state: dict) -> dict:
    """Every model scores every search API's results for each question."""
    from benchmark.agents.search_evaluator import SearchEvaluator

    evaluator = SearchEvaluator()
    state["search_eval"] = evaluator.evaluate_all(
        state["questions"],
        state["search_results"],
    )
    return state


def answer_node(state: dict) -> dict:
    """Each model answers each question from merged search results."""
    from benchmark.agents.answer_agent import AnswerAgent
    from benchmark.config import MODELS

    agent = AnswerAgent()
    model_answers = agent.run_all(state["questions"], state["merged_results"])

    provider_map = {m: p for p, names in MODELS.items() for m in names}
    for mn, answers in model_answers.items():
        for q_id, ans in answers.items():
            ans.setdefault("provider", provider_map.get(mn, "unknown"))

    state["model_answers"] = model_answers
    logger.info("answer_node: %d models answered", len(model_answers))
    return state


def cross_eval_node(state: dict) -> dict:
    """Every model judges every other model's answers (anonymized, self-excluded)."""
    from benchmark.agents.cross_evaluator import CrossEvaluator

    evaluator = CrossEvaluator()
    state["cross_eval"] = evaluator.evaluate_all(
        state["questions"],
        state["model_answers"],
    )
    return state


def aggregate_node(state: dict) -> dict:
    """
    Aggregate all scores into final rankings:
      - Best search API (averaged across all model-judges)
      - Best LLM (from cross-eval, self-excluded)
      - Best embedding (from embedding benchmark)
      - Best overall configuration
    """
    from benchmark.agents.performance_monitor import PerformanceMonitor
    from benchmark.config import MODELS, SEARCH_APIS

    monitor = PerformanceMonitor()
    performance = monitor.get_report()

    # ── Search API rankings ───────────────────────────────────────────────
    api_totals: dict[str, dict[str, list[float]]] = {
        api: {"relevance": [], "coverage": [], "authority": [], "freshness": []}
        for api in SEARCH_APIS
    }
    for model_name, q_data in state.get("search_eval", {}).items():
        for q_id, data in q_data.items():
            if data.get("error"):
                continue
            scores = data.get("scores", {})
            for api_key, api_scores in scores.items():
                # Normalize: LLM may return "SONAR", "Brave", etc.
                api_lower = api_key.lower().strip()
                if api_lower in api_totals and isinstance(api_scores, dict):
                    for metric in api_totals[api_lower]:
                        val = api_scores.get(metric, 0)
                        if isinstance(val, (int, float)):
                            api_totals[api_lower][metric].append(val)

    search_rankings: list[dict] = []
    for api, metrics in api_totals.items():
        avgs = {}
        for metric, vals in metrics.items():
            avgs[metric] = round(sum(vals) / len(vals), 2) if vals else 0.0
        avgs["overall"] = round(sum(avgs.values()) / max(len(avgs), 1), 2)
        avgs["n_judgments"] = sum(len(v) for v in metrics.values()) // max(len(metrics), 1)
        search_rankings.append({"api": api, **avgs})

    search_rankings.sort(key=lambda x: x["overall"], reverse=True)

    # ── LLM rankings (from cross-eval) ────────────────────────────────────
    cross_agg = state.get("cross_eval", {}).get("aggregated", {})
    llm_rankings = sorted(
        [{"model": m, **scores} for m, scores in cross_agg.items()],
        key=lambda x: x.get("overall", 0),
        reverse=True,
    )

    # ── Embedding rankings ────────────────────────────────────────────────
    emb_data = state.get("embedding_benchmark", {})
    emb_rankings = sorted(
        [
            {"model": name, **stats}
            for name, stats in emb_data.items()
            if stats.get("available")
        ],
        key=lambda x: x.get("dedup_ratio", 0),
        reverse=True,
    )

    # ── Best configuration ────────────────────────────────────────────────
    best_search = search_rankings[0]["api"] if search_rankings else "N/A"
    best_llm = llm_rankings[0]["model"] if llm_rankings else "N/A"
    best_embedding = emb_rankings[0]["model"] if emb_rankings else "N/A"

    # Failed models = those with 0 successful answers
    all_model_names = [m for p, names in MODELS.items() for m in names]
    failed = [
        m for m in all_model_names
        if all(
            state.get("model_answers", {}).get(m, {}).get(q["id"], {}).get("error")
            for q in state["questions"]
        )
    ]

    state["final_verdict"] = {
        "search_rankings": search_rankings,
        "llm_rankings": llm_rankings,
        "embedding_rankings": emb_rankings,
        "best_config": {
            "search_api": best_search,
            "llm": best_llm,
            "embedding": best_embedding,
        },
        "failed_models": failed,
    }
    state["performance"] = performance
    state["models_tested"] = [m for m in all_model_names if m not in failed]

    logger.info("aggregate_node: best config = %s + %s + %s",
                 best_search, best_llm, best_embedding)
    return state


def report_node(state: dict) -> dict:
    from benchmark.report.html_generator import generate_html_report, save_report

    payload = {
        "questions": state.get("questions", []),
        "search_results": state.get("search_results", {}),
        "merged_results": state.get("merged_results", {}),
        "search_eval": state.get("search_eval", {}),
        "model_answers": state.get("model_answers", {}),
        "cross_eval": state.get("cross_eval", {}),
        "models_tested": state.get("models_tested", []),
        "final_verdict": state.get("final_verdict", {}),
        "performance": state.get("performance", {}),
        "embedding_benchmark": state.get("embedding_benchmark", {}),
    }

    html = generate_html_report(payload)
    path = save_report(html)
    state["html_report"] = html
    state["report_path"] = path
    logger.info("report_node: saved to %s", path)
    return state


# ── Graph ─────────────────────────────────────────────────────────────────────

_NODES = [
    ("load_questions", load_questions_node),
    ("retrieval",      retrieval_node),
    ("search_eval",    search_eval_node),
    ("answer",         answer_node),
    ("cross_eval",     cross_eval_node),
    ("aggregate",      aggregate_node),
    ("report",         report_node),
]


def _build_langgraph():
    wf = StateGraph(dict)
    for name, fn in _NODES:
        wf.add_node(name, fn)
    wf.set_entry_point("load_questions")
    for i in range(len(_NODES) - 1):
        wf.add_edge(_NODES[i][0], _NODES[i + 1][0])
    wf.add_edge(_NODES[-1][0], END)
    return wf.compile()


def _run_sequential(state: dict) -> dict:
    for name, fn in _NODES:
        logger.info("Running: %s", name)
        state = fn(state)
    return state


def run_benchmark(questions_path: str | None = None, no_cache: bool = False) -> dict:
    if no_cache:
        from benchmark.utils.cache import CacheManager
        CacheManager().clear()

    state: dict = {
        "questions_path": questions_path,
        "questions": [],
        "search_results": {},
        "merged_results": {},
        "search_eval": {},
        "model_answers": {},
        "cross_eval": {},
        "embedding_benchmark": {},
        "final_verdict": {},
        "performance": {},
        "models_tested": [],
        "html_report": "",
    }

    if _LANGGRAPH_AVAILABLE:
        return _build_langgraph().invoke(state)
    return _run_sequential(state)
