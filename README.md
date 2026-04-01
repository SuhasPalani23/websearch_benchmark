# Web Search Benchmark

A **multi-agent benchmarking system** that evaluates web search APIs, LLMs, and embedding models to find the **best configuration** for search + summarization workflows.

Given a set of research questions, the system:
1. Retrieves results from 5 search APIs (isolated per API)
2. Every LLM scores each search API's results (no single-judge bias)
3. Every LLM answers each question from merged sources
4. Every LLM judges every other LLM's answer (anonymized, self-scores excluded)
5. 6 embedding models are benchmarked for deduplication quality
6. Produces a detailed HTML report with the best configuration recommendation

---

## Architecture

```
Load Questions
      |
Retrieval (per question x per search API, isolated)
      |
Embedding Benchmark (6 models compared on dedup quality)
      |
Search Evaluation (every LLM scores all 5 APIs per question)
      |
Answer Phase (every LLM answers from merged results)
      |
Cross-Evaluation (every LLM judges every other, anonymized)
      |
Aggregate Rankings (best search API + best LLM + best embedding)
      |
HTML Report
```

---

## Prerequisites

- Python 3.10+
- API keys for the providers you want to benchmark

---

## Installation

```bash
# Clone the repo
git clone git@github.com:SuhasPalani23/websearch_benchmark.git
cd websearch_benchmark

# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Configure API keys
cp .env.example .env
# Edit .env and fill in your keys
```

---

## Configuration

Edit `.env` with your API credentials:

| Variable | Provider | Required For |
|---|---|---|
| `OPENAI_API_KEY` | OpenAI | LLM answering + search evaluation + OpenAI web search |
| `ANTHROPIC_API_KEY` | Anthropic | LLM answering (Claude models) |
| `GEMINI_API_KEY` | Google | LLM answering (Gemini) + Google embedding models |
| `PERPLEXITY_API_KEY` | Perplexity | Perplexity search retrieval |
| `BRAVE_API_KEY` | Brave Search | Brave search retrieval |
| `TAVILY_API_KEY` | Tavily | Tavily search retrieval |
| `SERPAPI_API_KEY` | SerpAPI | Google News search retrieval |

Minimum: at least one LLM key + at least one search key. Missing providers are skipped.

---

## Usage

```bash
# Standard run (uses cached search results if available)
python -m benchmark.main

# Fresh run (clears cache, re-fetches all search results)
python -m benchmark.main --no-cache

# Open HTML report in browser when done
python -m benchmark.main --open-report

# Use custom questions
python -m benchmark.main --questions path/to/questions.json

# Save results as JSON
python -m benchmark.main --json-output results.json

# Full example
python -m benchmark.main --no-cache --open-report --json-output results.json
```

---

## Benchmark Questions

Questions are defined in `benchmark/questions/benchmark_questions.json`:

```json
{
  "questions": [
    {
      "id": "GEO_001",
      "topic": "geopolitics",
      "question": "Your research question here"
    }
  ]
}
```

Add or modify questions to test what matters for your use case. The system is designed to work with any research question — the search APIs and LLMs are evaluated on how well they handle whatever you throw at them.

---

## Output

| Path | Contents |
|---|---|
| `reports/benchmark_report_*.html` | Full HTML report with rankings, charts, and all data |
| `cache/*.json` | Cached search results (reused across runs, TTL: 24h) |
| `logs/benchmark.log` | Detailed execution log |

### HTML Report Sections

1. **Best Configuration** — recommended search API + LLM + embedding combo
2. **Search API Rankings** — all 5 APIs scored by all LLMs on relevance, coverage, authority, freshness
3. **LLM Rankings** — cross-evaluation results (every model judges every other)
4. **Embedding Benchmark** — 6 models compared on dedup quality, latency, cost
5. **Retrieved Sources** — per question, per API, with full URLs and dates
6. **Search Quality Scores** — detailed per-judge, per-API scoring breakdown
7. **Model Answers** — each LLM's answer with token usage, latency, cost
8. **Cross-Evaluation Matrix** — compact judge-vs-target scoring grid
9. **Performance Metrics** — latency and cost comparison charts

---

## Models and APIs

### Search APIs
| API | Type | Endpoint |
|---|---|---|
| Perplexity (sonar) | Dedicated search | `/search` |
| Brave Search | Dedicated search | `/res/v1/web/search` |
| Tavily | Dedicated search | `/search` |
| SerpAPI | Google scraper | `/search.json` |
| OpenAI | Responses API + web_search_preview | `/v1/responses` |

### LLMs (configurable in `config.py`)
- **OpenAI**: o3-mini, o4-mini, gpt-5, gpt-5-mini, gpt-5-nano, gpt-4.1, gpt-4.1-mini
- **Anthropic**: claude-opus-4-6, claude-sonnet-4-6, claude-opus-4-5, claude-sonnet-4-5, claude-opus-4-1, claude-haiku-4-5
- **Google**: gemini-2.5-flash

### Embedding Models
| Model | Backend | Cost |
|---|---|---|
| all-MiniLM-L6-v2 | Local (sentence-transformers) | Free |
| bge-base-en-v1.5 | Local (sentence-transformers) | Free |
| text-embedding-3-small | OpenAI API | $0.02/M tokens |
| text-embedding-3-large | OpenAI API | $0.13/M tokens |
| gemini-embedding-001 | Google API | $0.025/M tokens |
| gemini-embedding-2-preview | Google API | $0.025/M tokens |

---

## Project Structure

```
websearch_benchmark/
  benchmark/
    questions/           Benchmark questions (JSON)
    retrievers/          Search API clients (5 providers)
    models/              LLM clients (OpenAI, Anthropic, Gemini, Perplexity)
    embeddings/          Multi-backend embedding system (6 models)
    agents/
      search_evaluator   Every model scores search APIs
      answer_agent       Every model answers from merged results
      cross_evaluator    Every model judges every other model
    report/
      html_generator     Single-file HTML report with inline CSS
    graph.py             LangGraph pipeline orchestration
    config.py            Models, APIs, costs, settings
    main.py              CLI entry point
    utils/
      cache              JSON file cache for search results
      retry              Retry with exponential backoff for rate limits
      json_parser        Robust JSON extraction from LLM output
      metrics            Token, cost, and latency tracker
  .github/workflows/     Security check (blocks API key leaks)
  .githooks/             Local pre-commit hook (key detection)
  .env.example           Template for API keys
  requirements.txt       Python dependencies
```

---

## Rate Limit Handling

The system handles rate limits at multiple levels:

- **Per-provider semaphores** — limits concurrent API calls (OpenAI: 5, Gemini: 1, Anthropic: 1)
- **Retry with exponential backoff** — all HTTP calls retry on 429/5xx errors
- **Anthropic billing circuit breaker** — detects "credits exhausted" and stops all further calls
- **Gemini retry** — 15s/30s/60s backoff on rate limit errors
- **OpenAI/Anthropic SDKs** — have built-in retry logic

---

## Security

Two layers prevent API key leaks:

1. **Local pre-commit hook** (`.githooks/pre-commit`) — scans staged files before commit, blocks if keys found
2. **GitHub Actions** (`.github/workflows/security-check.yml`) — scans on push/PR to main, verifies `.env` is gitignored

---

## Cost Estimate

A typical run with 3 questions and 8 models:

| Phase | API Calls | Estimated Cost |
|---|---|---|
| Search retrieval | 15 | ~$0.01 |
| Search evaluation | 24 | ~$0.10 |
| Model answers | 24 | ~$0.30 |
| Cross-evaluation | 24 | ~$0.10 |
| Embedding benchmark | 6 | ~$0.001 |
| **Total** | **~93** | **~$0.50 - $2.00** |

Cost varies based on which LLMs are enabled. GPT-5 is the most expensive ($0.94 per run alone).
