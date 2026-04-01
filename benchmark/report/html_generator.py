"""
HTML Report Generator — Web Search Benchmark.

Sections:
  1. Hero + Best Configuration card
  2. Overview (questions, models, APIs, costs)
  3.  Search API Rankings (table + bar chart)
  4. LLM Rankings from cross-evaluation (table + chart)
  5. Embedding Model Benchmark (table + charts)
  6. Per-Question Search Results (collapsible, per API)
  7. Per-Question Search Scores (all models as judges, per API)
  8. Model Answers (collapsible, per question per model)
  9. Cross-Evaluation Detail (who scored whom)
  10. Performance Metrics (latency, tokens, cost per model)
  11. Failed Models
"""
from __future__ import annotations

import html
import os
from datetime import datetime

from benchmark.config import COST_PER_1K_TOKENS, REPORTS_DIR, SEARCH_APIS
from benchmark.utils.logger import get_logger

logger = get_logger(__name__)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _sc(score) -> str:
    try:
        s = float(score)
    except (TypeError, ValueError):
        return "#94a3b8"
    return "#22c55e" if s >= 8 else ("#f59e0b" if s >= 6 else "#ef4444")


def _badge(score, label="") -> str:
    try:
        d = f"{float(score):.1f}"
    except (TypeError, ValueError):
        d = "N/A"
    lbl = html.escape(f"{label} " if label else "")
    return f'<span class="badge" style="background:{_sc(score)}">{lbl}{d}</span>'


def _tbl(headers, rows) -> str:
    th = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    trs = []
    for row in rows:
        cells = "".join(
            f"<td>{c}</td>" if str(c).lstrip().startswith("<") else f"<td>{html.escape(str(c))}</td>"
            for c in row
        )
        trs.append(f"<tr>{cells}</tr>")
    return f"<table><thead><tr>{th}</tr></thead><tbody>{''.join(trs)}</tbody></table>"


def _collapse(title, body, open_=False) -> str:
    attr = " open" if open_ else ""
    return (
        f'<details{attr} class="coll">'
        f"<summary>{title}</summary>"
        f'<div class="cb">{body}</div></details>'
    )


def _bar(items, color_fn=None, unit="", width=560) -> str:
    if not items:
        return "<p>No data.</p>"
    bh, gap, lw = 24, 7, 240
    bw = width - lw - 80
    sh = len(items) * (bh + gap) + 8
    mx = max((v for _, v in items), default=1) or 1
    bars = []
    for i, (lbl, val) in enumerate(items):
        w = max(int((val / mx) * bw), 2)
        y = i * (bh + gap)
        c = color_fn(val) if color_fn else "#6366f1"
        bars.append(
            f'<text x="0" y="{y+bh-5}" font-size="11" fill="#475569">{html.escape(str(lbl)[:35])}</text>'
            f'<rect x="{lw}" y="{y}" width="{w}" height="{bh}" fill="{c}" rx="3"/>'
            f'<text x="{lw+w+5}" y="{y+bh-5}" font-size="10" fill="#334155">{val:.2f}{html.escape(unit)}</text>'
        )
    return f'<svg width="{width}" height="{sh}" xmlns="http://www.w3.org/2000/svg">{"".join(bars)}</svg>'


CSS = """
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:'Inter',-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;
     background:#f0f2f5;color:#1a1a2e;line-height:1.65;font-size:14.5px}
.wrap{max-width:1240px;margin:0 auto;padding:32px 24px}
h1{font-size:2rem;font-weight:800;letter-spacing:-.02em}
h2{font-size:1.15rem;font-weight:700;color:#334155;margin:40px 0 14px;
   border-bottom:2px solid #e2e8f0;padding-bottom:7px}
h3{font-size:.95rem;font-weight:600;color:#475569;margin:16px 0 8px}
.hero{background:linear-gradient(135deg,#1e1b4b,#4338ca);
      border-radius:16px;padding:32px 40px;margin-bottom:28px;color:#fff}
.hero h1{color:#fff;margin-bottom:6px}
.hero p{opacity:.82;font-size:.9rem}
.config-card{background:#fff;border:2px solid #6366f1;border-radius:14px;
             padding:24px 30px;margin-bottom:28px;display:flex;gap:24px;
             align-items:center;flex-wrap:wrap}
.config-card .icon{font-size:2.4rem}
.config-item{flex:1;min-width:160px}
.config-item .label{font-size:.72rem;text-transform:uppercase;letter-spacing:.08em;
                     color:#6366f1;font-weight:700}
.config-item .value{font-size:1.1rem;font-weight:700;color:#1e1b4b;margin-top:2px}
.card{background:#fff;border-radius:12px;box-shadow:0 1px 4px rgba(0,0,0,.06);
      padding:22px 26px;margin-bottom:20px}
table{width:100%;border-collapse:collapse;font-size:.84rem;margin-top:10px}
th{background:#f8fafc;padding:10px 14px;text-align:left;font-weight:600;
   border-bottom:2px solid #e2e8f0;white-space:nowrap;font-size:.78rem;
   text-transform:uppercase;letter-spacing:.04em;color:#64748b}
td{padding:9px 14px;border-bottom:1px solid #f1f5f9;vertical-align:top}
tr:hover td{background:#fafbff}
.badge{display:inline-block;padding:3px 10px;border-radius:20px;
       color:#fff;font-size:.75rem;font-weight:700;white-space:nowrap}
details.coll{border:1px solid #e2e8f0;border-radius:10px;margin:8px 0;background:#fff}
details.coll summary{cursor:pointer;padding:12px 18px;font-weight:600;
   background:#f8fafc;border-radius:10px;list-style:none;font-size:.9rem;
   user-select:none}
details.coll summary::-webkit-details-marker{display:none}
details.coll summary::before{content:"▸ ";color:#94a3b8;font-size:.8em}
details[open].coll summary::before{content:"▾ "}
.cb{padding:18px}
.pill{display:inline-block;padding:3px 12px;border-radius:12px;font-size:.75rem;
      font-weight:600;margin:3px}
.pill-ok{background:#f0fdf4;border:1px solid #86efac;color:#166534}
.pill-fail{background:#fef2f2;border:1px solid #fca5a5;color:#b91c1c}
.pill-api{background:#ede9fe;border:1px solid #c4b5fd;color:#5b21b6}
.rank-1{background:#fefce8 !important}
.cost{font-weight:700;color:#7c3aed}
.answer-box{background:#f8fafc;border-left:3px solid #6366f1;padding:14px 18px;
            border-radius:0 8px 8px 0;font-size:.84rem;white-space:pre-wrap;
            word-break:break-word;max-height:300px;overflow-y:auto;margin:8px 0}
.grid-2{display:grid;grid-template-columns:1fr 1fr;gap:18px}
.grid-3{display:grid;grid-template-columns:1fr 1fr 1fr;gap:14px}
@media(max-width:800px){.grid-2,.grid-3{grid-template-columns:1fr}}
.mono{font-family:'JetBrains Mono',monospace;font-size:.82rem}
"""


# ── Main ──────────────────────────────────────────────────────────────────────

def generate_html_report(R: dict) -> str:  # noqa: C901
    questions    = R.get("questions", [])
    s_results    = R.get("search_results", {})
    merged       = R.get("merged_results", {})
    s_eval       = R.get("search_eval", {})
    m_answers    = R.get("model_answers", {})
    cross        = R.get("cross_eval", {})
    models_ok    = R.get("models_tested", [])
    verdict      = R.get("final_verdict", {})
    perf         = R.get("performance", {})
    emb          = R.get("embedding_benchmark", {})
    failed       = verdict.get("failed_models", [])
    ts           = datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")

    best = verdict.get("best_config", {})
    s_rank = verdict.get("search_rankings", [])
    l_rank = verdict.get("llm_rankings", [])
    e_rank = verdict.get("embedding_rankings", [])

    # ── 1. Hero ───────────────────────────────────────────────────────────
    hero = (
        f'<div class="hero"><h1>Web Search Benchmark Report</h1>'
        f'<p>{ts} · {len(questions)} questions · {len(models_ok)} models · '
        f'{len(SEARCH_APIS)} search APIs · {len(emb)} embedding models</p></div>'
    )

    # ── 2. Best Config Card ───────────────────────────────────────────────
    cfg_card = (
        f'<div class="config-card">'
        f'<div class="icon"></div>'
        f'<div class="config-item"><div class="label">Best Search API</div>'
        f'<div class="value">{html.escape(best.get("search_api","N/A"))}</div></div>'
        f'<div class="config-item"><div class="label">Best LLM</div>'
        f'<div class="value">{html.escape(best.get("llm","N/A"))}</div></div>'
        f'<div class="config-item"><div class="label">Best Embedding</div>'
        f'<div class="value">{html.escape(best.get("embedding","N/A"))}</div></div>'
        f'</div>'
    )

    # ── 3. Search API Rankings ────────────────────────────────────────────
    sr_rows = []
    for i, r in enumerate(s_rank):
        sr_rows.append([
            f"#{i+1}", r["api"],
            _badge(r.get("relevance")), _badge(r.get("coverage")),
            _badge(r.get("authority")), _badge(r.get("freshness")),
            _badge(r.get("overall")),
        ])

    sr_chart = _bar(
        [(r["api"], r.get("overall", 0)) for r in s_rank],
        color_fn=lambda v: "#22c55e" if v >= 8 else ("#f59e0b" if v >= 6 else "#ef4444"),
        unit="/10",
    )

    search_section = (
        '<h2>Search API Rankings</h2><div class="card">'
        '<p style="color:#64748b;font-size:.83rem;margin-bottom:10px">'
        'Averaged across ALL model judges and questions. No single-judge bias.</p>'
        + _tbl(["Rank", "API", "Relevance", "Coverage", "Authority", "Freshness", "Overall"], sr_rows)
        + f'<h3 style="margin-top:18px">Overall Score Comparison</h3>{sr_chart}'
        + '</div>'
    )

    # ── 4. LLM Rankings ───────────────────────────────────────────────────
    lr_rows = []
    for i, r in enumerate(l_rank):
        lr_rows.append([
            f"#{i+1}", r.get("model", ""),
            _badge(r.get("avg_relevance")), _badge(r.get("avg_accuracy")),
            _badge(r.get("avg_depth")), _badge(r.get("avg_citation_quality")),
            _badge(r.get("overall")),
        ])

    lr_chart = _bar(
        [(r.get("model",""), r.get("overall", 0)) for r in l_rank],
        color_fn=lambda v: "#22c55e" if v >= 8 else ("#f59e0b" if v >= 6 else "#ef4444"),
        unit="/10",
    )

    llm_section = (
        '<h2>LLM Rankings (Cross-Evaluation)</h2><div class="card">'
        '<p style="color:#64748b;font-size:.83rem;margin-bottom:10px">'
        'Every model judged every other model\'s answers. Self-scores excluded.</p>'
        + _tbl(["Rank", "Model", "Relevance", "Accuracy", "Depth", "Citations", "Overall"], lr_rows)
        + f'<h3 style="margin-top:18px">Overall Score Comparison</h3>{lr_chart}'
        + '</div>'
    )

    # ── 5. Embedding Benchmark ────────────────────────────────────────────
    emb_rows = []
    for r in e_rank:
        emb_rows.append([
            r.get("model", ""), str(r.get("embedding_dim", "")),
            r.get("backend", ""),
            f'{r.get("articles_kept",0)}/{r.get("articles_input",0)}',
            f'{r.get("dedup_ratio",0)}%',
            f'{r.get("avg_similarity",0):.4f}',
            f'{r.get("latency_ms",0):.0f}ms',
            f'${r.get("cost_usd",0):.6f}',
        ])

    emb_lat = _bar(
        [(r.get("model",""), r.get("latency_ms",0)) for r in e_rank],
        color_fn=lambda v: "#22c55e" if v < 200 else ("#f59e0b" if v < 1000 else "#ef4444"),
        unit="ms",
    )
    emb_ded = _bar(
        [(r.get("model",""), r.get("dedup_ratio",0)) for r in e_rank],
        color_fn=lambda _: "#6366f1", unit="%",
    )

    emb_section = (
        '<h2>Embedding Model Benchmark</h2><div class="card">'
        + _tbl(["Model", "Dim", "Backend", "Kept/Total", "Dedup%", "Avg Sim", "Latency", "Cost"], emb_rows)
        + '<div class="grid-2">'
        + f'<div><h3>Latency</h3>{emb_lat}</div>'
        + f'<div><h3>Dedup Aggressiveness</h3>{emb_ded}</div>'
        + '</div></div>'
    )

    # ── 6. Per-Question Search Results ────────────────────────────────────
    src_parts = ['<h2>Retrieved Sources (per Search API)</h2>']
    for q in questions:
        q_id = q["id"]
        api_blocks = []
        for api in SEARCH_APIS:
            articles = s_results.get(q_id, {}).get(api, [])
            rows = []
            for i, a in enumerate(articles, 1):
                url = a.get("url", "")
                link = f'<a href="{html.escape(url)}" target="_blank" rel="noopener" style="color:#4338ca;word-break:break-all;font-size:.8rem">{html.escape(url)}</a>' if url else ""
                rows.append([str(i), a.get("title", ""), link, a.get("source", ""), a.get("published_date", "")])
            t = _tbl(["#", "Title", "URL", "Source", "Date"], rows) if rows else "<p><em>No results</em></p>"
            api_blocks.append(f'<h3><span class="pill pill-api">{api}</span> {len(articles)} results</h3>{t}')

        src_parts.append(_collapse(
            f'<span class="mono">{q_id}</span> · {html.escape(q["question"][:80])}',
            "".join(api_blocks),
            open_=(q == questions[0]),
        ))

    # ── 7. Search Scores Detail ───────────────────────────────────────────
    score_parts = ['<h2>Search Quality Scores (per model judge)</h2>']
    for q in questions:
        q_id = q["id"]
        rows = []
        for model_name in models_ok:
            data = s_eval.get(model_name, {}).get(q_id, {})
            if data.get("error"):
                rows.append([model_name, "ERR", "", "", "", "", ""])
                continue
            scores = data.get("scores", {})
            best_api = data.get("best_api", "")
            for api in SEARCH_APIS:
                a = scores.get(api, {})
                rows.append([
                    model_name, api,
                    _badge(a.get("relevance")), _badge(a.get("coverage")),
                    _badge(a.get("authority")), _badge(a.get("freshness")),
                    "BEST" if api == best_api else "",
                ])

        score_parts.append(_collapse(
            f'<span class="mono">{q_id}</span> · Search scores from all judges',
            _tbl(["Judge Model", "API", "Relevance", "Coverage", "Authority", "Freshness", "Best?"], rows),
        ))

    # ── 8. Model Answers ──────────────────────────────────────────────────
    ans_parts = ['<h2>Model Answers</h2>']
    for q in questions:
        q_id = q["id"]
        model_blocks = []
        for mn in models_ok:
            ans = m_answers.get(mn, {}).get(q_id, {})
            if ans.get("error"):
                body = f'<div class="answer-box" style="color:#dc2626">{html.escape(str(ans["error"])[:300])}</div>'
            else:
                tokens = ans.get("tokens", {})
                body = (
                    f'<p style="font-size:.78rem;color:#64748b">'
                    f'Latency: {ans.get("latency_ms",0):.0f}ms · '
                    f'Tokens: {tokens.get("total",0):,} '
                    f'(in:{tokens.get("input",0):,} out:{tokens.get("output",0):,}) · '
                    f'Est. cost: ${(tokens.get("total",0)/1000)*COST_PER_1K_TOKENS.get(mn,0.001):.4f}'
                    f'</p>'
                    f'<div class="answer-box">{html.escape(ans.get("answer","")[:2000])}</div>'
                )
                facts = ans.get("key_facts", [])
                if facts:
                    body += "<h3>Key Facts</h3><ul>" + "".join(f"<li>{html.escape(f)}</li>" for f in facts) + "</ul>"

            model_blocks.append(_collapse(f'{mn}', body))

        ans_parts.append(_collapse(
            f'<span class="mono">{q_id}</span> · {html.escape(q["question"][:80])}',
            "".join(model_blocks),
        ))

    # ── 9. Cross-Eval Detail (compact matrix) ────────────────────────────
    cross_raw = cross.get("raw", {})
    cross_maps = cross.get("label_maps", {})
    cross_parts = ['<h2>Cross-Evaluation Matrix</h2>'
                   '<p style="color:#64748b;font-size:.83rem;margin-bottom:8px">'
                   'Each cell = average score given by the judge (row) to the target (column). '
                   'Self-scores shown in gray italics and excluded from rankings.</p>']
    for q in questions:
        q_id = q["id"]
        lmap = cross_maps.get(q_id, {})
        rmap = {v: k for k, v in lmap.items()}

        # Build matrix: judge → target → avg score
        target_models = [m for m in models_ok if m in lmap]
        if not target_models:
            continue

        # Header row
        headers = ["Judge \\ Target"] + [m[:12] for m in target_models]
        matrix_rows = []
        for judge in models_ok:
            data = cross_raw.get(judge, {}).get(q_id, {})
            if data.get("error"):
                continue
            scores = data.get("scores", {})
            row = [judge]
            for target in target_models:
                target_label = lmap.get(target, "")
                s = scores.get(target_label, {})
                if not isinstance(s, dict):
                    row.append("-")
                    continue
                avg = sum(s.get(k, 0) or 0 for k in ("relevance", "accuracy", "depth", "citation_quality")) / 4
                is_self = (target == judge)
                if is_self:
                    row.append(f'<span style="color:#94a3b8;font-style:italic">{avg:.1f}</span>')
                else:
                    row.append(_badge(avg))
            matrix_rows.append(row)

        cross_parts.append(_collapse(
            f'<span class="mono">{q_id}</span> · Score matrix (row judges column)',
            _tbl(headers, matrix_rows),
        ))

    # ── 10. Performance ───────────────────────────────────────────────────
    perf_rows = sorted(
        [
            [m, f'{s.get("avg_latency_ms",0):.0f}ms', f'{s.get("total_tokens",0):,}',
             f'${s.get("total_cost_usd",0):.4f}', f'{s.get("calls",0)}',
             f'{s.get("error_rate",0)*100:.0f}%']
            for m, s in perf.items()
        ],
        key=lambda r: float(r[1].replace("ms", "")),
    )

    perf_lat = _bar(
        sorted([(m, s.get("avg_latency_ms",0)) for m, s in perf.items()], key=lambda x: x[1]),
        color_fn=lambda v: "#6366f1" if v < 3000 else ("#f59e0b" if v < 8000 else "#ef4444"),
        unit="ms",
    )
    perf_cost = _bar(
        sorted([(m, s.get("total_cost_usd",0)) for m, s in perf.items()], key=lambda x: x[1]),
        color_fn=lambda v: "#22c55e" if v < 0.05 else ("#f59e0b" if v < 0.2 else "#ef4444"),
        unit="$",
    )

    perf_section = (
        '<h2>Performance & Cost Metrics</h2><div class="card">'
        + _tbl(["Model", "Avg Latency", "Total Tokens", "Total Cost", "API Calls", "Error Rate"], perf_rows)
        + '<div class="grid-2">'
        + f'<div><h3>Latency Comparison</h3>{perf_lat}</div>'
        + f'<div><h3>Cost Comparison</h3>{perf_cost}</div>'
        + '</div></div>'
    )

    # ── 11. Failed Models ─────────────────────────────────────────────────
    fail_section = ""
    if failed:
        pills = "".join(f'<span class="pill pill-fail">{html.escape(m)}</span>' for m in failed)
        fail_section = (
            '<h2>Failed Models</h2><div class="card">'
            f'<p style="color:#64748b;font-size:.83rem;margin-bottom:8px">'
            f'These models errored on all questions and were excluded.</p>{pills}</div>'
        )

    # ── Assemble ──────────────────────────────────────────────────────────
    body = (
        hero + cfg_card
        + search_section
        + llm_section
        + emb_section
        + "".join(src_parts)
        + "".join(score_parts)
        + "".join(ans_parts)
        + "".join(cross_parts)
        + perf_section
        + fail_section
    )

    return (
        "<!DOCTYPE html>"
        '<html lang="en"><head>'
        '<meta charset="UTF-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<link rel="preconnect" href="https://fonts.googleapis.com">'
        '<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&'
        'family=JetBrains+Mono:wght@400;600&display=swap" rel="stylesheet">'
        f'<title>Web Search Benchmark – {ts}</title>'
        f'<style>{CSS}</style>'
        f'</head><body><div class="wrap">{body}</div></body></html>'
    )


def save_report(html_content: str) -> str:
    os.makedirs(REPORTS_DIR, exist_ok=True)
    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(REPORTS_DIR, f"benchmark_report_{timestamp}.html")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(html_content)
    logger.info("Report saved: %s", path)
    return path
