# 🔍 Web Search Benchmark

A **production-grade multi-agent framework** that benchmarks web search + LLM reasoning across **Geopolitics**, **Sports**, and **Technology** topics.

---

## Architecture

```
Query Orchestrator
       │
       ▼
  Retrieval Node  ──── Perplexity / Brave / Tavily / SerpAPI / OpenAI
       │
       ▼
  Retrieval Auditor  ─── dedup + quality scoring
       │
       ▼
  Summarization Agent  ─── all LLMs run in parallel
       │
       ▼
  Evaluation Agents:
    ├── Reasoning Trace Auditor  (fidelity score)
    ├── Fact Verification Agent  (accuracy score)
    └── Temporal Consistency Agent (freshness score)
       │
       ▼
  Comparative Consensus Judge  ─── rankings + winner
       │
       ▼
  HTML Report Generator
```

---

## Prerequisites

- Python **3.10+**
- API keys for the providers you want to benchmark (see [Configuration](#configuration))

---

## Installation

```bash
# 1. Clone the repo
git clone <repo-url>
cd "Websearch benchmark"

# 2. Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate        # macOS / Linux
# venv\Scripts\activate.bat     # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure your API keys
cp .env.example .env
# Edit .env and fill in your keys
```

---

## Configuration

Edit `.env` with your API credentials:

| Variable | Provider | Where to get it |
|---|---|---|
| `OPENAI_API_KEY` | OpenAI (GPT-4.1, GPT-4o, o3) | [platform.openai.com/api-keys](https://platform.openai.com/api-keys) |
| `ANTHROPIC_API_KEY` | Anthropic (Claude models) | [console.anthropic.com](https://console.anthropic.com/settings/keys) |
| `GEMINI_API_KEY` | Google (Gemini models) | [aistudio.google.com](https://aistudio.google.com/app/apikey) |
| `PERPLEXITY_API_KEY` | Perplexity (Sonar models) | [perplexity.ai/settings/api](https://www.perplexity.ai/settings/api) |
| `BRAVE_API_KEY` | Brave Search | [api.search.brave.com](https://api.search.brave.com/register) |
| `TAVILY_API_KEY` | Tavily | [tavily.com](https://tavily.com) |
| `SERPAPI_API_KEY` | SerpAPI (Google) | [serpapi.com/dashboard](https://serpapi.com/dashboard) |

> **Minimum setup**: You need at least one LLM key (e.g. `ANTHROPIC_API_KEY`) and at least one search key (e.g. `PERPLEXITY_API_KEY`) to run the benchmark. Missing providers are skipped gracefully.

---

## Usage

### Basic run (all topics, all configured models)
```bash
python -m benchmark.main
```

### Select specific topics
```bash
python -m benchmark.main --topics geopolitics technology
```

### Run with 3 iterations (averaged results)
```bash
python -m benchmark.main --iterations 3
```

### Skip cache + open report in browser
```bash
python -m benchmark.main --no-cache --open-report
```

### Filter to specific models
```bash
python -m benchmark.main --models gpt-4o claude-sonnet-4-5 gemini-2.5-flash
```

### Save results as JSON + custom output directory
```bash
python -m benchmark.main --json-output results.json --output-dir ./my_reports
```

### Full example
```bash
python -m benchmark.main \
  --topics geopolitics sports \
  --iterations 3 \
  --no-cache \
  --open-report \
  --json-output results.json
```

### Verify API keys
```bash
python test_api.py
```

---

## Output

| File | Description |
|---|---|
| `reports/benchmark_report_YYYYMMDD_HHMMSS.html` | Full interactive HTML report |
| `logs/benchmark.log` | Detailed execution logs |
| `cache/*.json` | Cached search results (TTL: 24h) |

The HTML report includes:
- **Winner summary** with justification
- **Per-model outputs** (collapsible sections)
- **Evaluation score tables** with color coding (green ≥8, yellow ≥6, red <6)
- **Latency comparison** SVG chart
- **Cost breakdown** per model
- **Final rankings**

---

## Models Tested

### Perplexity
- `sonar-reasoning-pro`
- `sonar-deep-research`

### OpenAI
- `gpt-4.1`
- `gpt-4o`
- `o3`

### Anthropic
- `claude-opus-4-5`
- `claude-sonnet-4-5`
- `claude-haiku-4-5-20251001`
- `claude-sonnet-3-7`

### Google Gemini
- `gemini-2.5-pro`
- `gemini-2.5-flash`
- `gemini-2.0-flash`

---

## Agent Descriptions

| Agent | Role |
|---|---|
| **Query Orchestrator** | Generates 5 diverse, freshness-focused queries per topic per search API |
| **Retrieval Auditor** | Deduplicates results, filters low-quality sources, scores relevance/authority/freshness |
| **Summarization Agent** | Runs all LLMs in parallel against the top articles |
| **Reasoning Trace Auditor** | Checks if model outputs are grounded in sources (fidelity score 0-10) |
| **Fact Verification Agent** | Cross-checks claims against source snippets (accuracy score 0-10) |
| **Temporal Consistency Agent** | Ensures recent context is prioritized (freshness score 0-10) |
| **Consensus Judge** | Pairwise model comparisons, produces final rankings and winner |
| **Performance Monitor** | Tracks latency, token usage, and cost per model |

---

## Troubleshooting

**`ModuleNotFoundError: No module named 'benchmark'`**
```bash
# Make sure you're running from the project root
cd "Websearch benchmark"
python -m benchmark.main
```

**`sentence-transformers` not installing**
```bash
# Install without it – URL-based dedup will be used as fallback
pip install -r requirements.txt --ignore-requires-python
# Or skip it:
pip install $(grep -v sentence-transformers requirements.txt | grep -v numpy)
```

**Slow `sonar-deep-research` calls**
The deep research model can take 30-120 seconds per call. This is expected. Use `--models` to exclude it for faster runs:
```bash
python -m benchmark.main --models gpt-4o claude-sonnet-4-5 gemini-2.5-flash
```

**All models skipped / no results**
Check that your `.env` file is in the project root (`Websearch benchmark/`) and contains valid keys. Run `python test_api.py` to validate connectivity.

**LangGraph not installed**
The system falls back to sequential execution automatically. For the full graph experience:
```bash
pip install langgraph
```

---

## Project Structure

```
Websearch benchmark/
├── benchmark/
│   ├── agents/           # 8 specialized evaluation agents
│   ├── retrievers/       # Search API clients (Perplexity, Brave, Tavily, SerpAPI, OpenAI)
│   ├── models/           # LLM clients (OpenAI, Anthropic, Gemini, Perplexity)
│   ├── embeddings/       # Embedding-based deduplication
│   ├── report/           # HTML report generator
│   ├── utils/            # Cache, logger, metrics
│   ├── config.py         # Central configuration
│   ├── graph.py          # LangGraph pipeline
│   └── main.py           # CLI entry point
├── cache/                # Cached search results
├── logs/                 # Execution logs
├── reports/              # Generated HTML reports
├── test_api.py           # API key connectivity test
├── requirements.txt
├── .env.example
└── .env                  # Your keys (never commit this)
```
