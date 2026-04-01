"""
CLI entry point – question-driven Web Search Benchmark.

Usage:
    python -m benchmark.main
    python -m benchmark.main --no-cache --open-report
    python -m benchmark.main --questions path/to/custom_questions.json
    python -m benchmark.main --iterations 3
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _root not in sys.path:
    sys.path.insert(0, _root)

from benchmark.utils.logger import get_logger

logger = get_logger(__name__)


def _banner() -> None:
    try:
        from rich.console import Console
        from rich.panel import Panel
        Console().print(
            Panel(
                "[bold white]Web Search Benchmark[/bold white]",
                subtitle="Multi-Agent · Question-Driven · LLM Evaluation",
                border_style="bright_blue",
                padding=(1, 4),
            )
        )
    except ImportError:
        print("\n" + "=" * 60)
        print("  Web Search Benchmark – Multi-Agent Evaluation")
        print("=" * 60 + "\n")


def _print_questions(questions: list[dict]) -> None:
    try:
        from rich.console import Console
        from rich.table import Table
        c = Console()
        t = Table(title="Benchmark Questions", border_style="blue", show_lines=True)
        t.add_column("ID", style="cyan", width=10)
        t.add_column("Topic", width=12)
        t.add_column("Question")
        for q in questions:
            t.add_row(q["id"], q["topic"].title(), q["question"][:90] + ("…" if len(q["question"]) > 90 else ""))
        c.print(t)
    except ImportError:
        for q in questions:
            print(f"  [{q['id']}] {q['question']}")


def _print_results(state: dict) -> None:
    try:
        from rich.console import Console
        from rich.panel import Panel
        c = Console()
        verdict = state.get("final_verdict", {})
        best = verdict.get("best_config", {})

        c.print(Panel(
            f"[bold green]Search API:[/bold green] {best.get('search_api','N/A')}\n"
            f"[bold blue]LLM:[/bold blue] {best.get('llm','N/A')}\n"
            f"[bold magenta]Embedding:[/bold magenta] {best.get('embedding','N/A')}",
            title="Best Configuration",
            border_style="green",
        ))

        if state.get("report_path"):
            c.print(f"\n[bold]Full Report:[/bold] {state['report_path']}\n")
    except ImportError:
        verdict = state.get("final_verdict", {})
        best = verdict.get("best_config", {})
        print(f"\nBest: {best.get('search_api')} + {best.get('llm')} + {best.get('embedding')}")
        if state.get("report_path"):
            print(f"Report: {state['report_path']}\n")


def _open_report(path: str) -> None:
    try:
        if sys.platform == "darwin":
            subprocess.Popen(["open", path])
        elif sys.platform.startswith("linux"):
            subprocess.Popen(["xdg-open", path])
        elif sys.platform == "win32":
            os.startfile(path)
    except Exception:
        pass


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Multi-Agent Web Search Benchmark (question-driven)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--questions", metavar="FILE",
        help="Path to a custom questions JSON file. Defaults to the built-in 9-question set.",
    )
    parser.add_argument(
        "--iterations", type=int, default=1, metavar="N",
        help="Number of full benchmark runs to average (default: 1).",
    )
    parser.add_argument(
        "--no-cache", action="store_true",
        help="Clear the search result cache before running.",
    )
    parser.add_argument(
        "--open-report", action="store_true",
        help="Open the HTML report in the default browser when done.",
    )
    parser.add_argument(
        "--output-dir", metavar="DIR",
        help="Override the reports output directory.",
    )
    parser.add_argument(
        "--json-output", metavar="FILE",
        help="Also write results (without html) as JSON to this file.",
    )
    args = parser.parse_args()

    if args.output_dir:
        import benchmark.config as cfg
        cfg.REPORTS_DIR = os.path.abspath(args.output_dir)
        os.makedirs(cfg.REPORTS_DIR, exist_ok=True)

    _banner()

    # Preview the question set
    from benchmark.questions import load_questions
    questions = load_questions(args.questions)
    print(f"\nLoaded {len(questions)} benchmark questions:\n")
    _print_questions(questions)
    print()

    from benchmark.graph import run_benchmark

    all_states = []
    for iteration in range(1, args.iterations + 1):
        if args.iterations > 1:
            print(f"\n─── Iteration {iteration}/{args.iterations} ───")
        t0 = time.perf_counter()
        try:
            state = run_benchmark(
                questions_path=args.questions,
                no_cache=args.no_cache,
            )
            elapsed = time.perf_counter() - t0
            all_states.append(state)
            print(f"Iteration {iteration} done in {elapsed:.1f}s")
        except KeyboardInterrupt:
            print("\nInterrupted.")
            return 1
        except Exception as exc:
            logger.error("Iteration %d failed: %s", iteration, exc, exc_info=True)
            print(f"Iteration {iteration} ERROR: {exc}")

    if not all_states:
        print("No successful iterations.")
        return 1

    final_state = all_states[-1]
    _print_results(final_state)

    if args.json_output:
        try:
            payload = {k: v for k, v in final_state.items() if k != "html_report"}
            with open(args.json_output, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, ensure_ascii=False, indent=2, default=str)
            print(f"JSON output: {args.json_output}")
        except Exception as exc:
            logger.warning("JSON write failed: %s", exc)

    if args.open_report and final_state.get("report_path"):
        _open_report(final_state["report_path"])

    return 0


if __name__ == "__main__":
    sys.exit(main())
