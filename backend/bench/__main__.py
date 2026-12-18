"""Command-line entry point.

    python -m backend.bench run                       # full fixture suite, real model
    python -m backend.bench run --provider scripted   # harness self-test, no API key
    python -m backend.bench run --trials 3 --tasks rail_status_en shop_price
    python -m backend.bench run --suite live          # optional, real sites, not reproducible
    python -m backend.bench report [results.json]     # Markdown table for a saved run
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path
from typing import Any

from backend.bench.report import render_markdown
from backend.bench.runner import ARMS, PROVIDERS, BenchConfig, load_latest, run_benchmark
from backend.config import get_settings
from backend.models.llm import ModelNotConfiguredError


async def _print_event(event: dict[str, Any]) -> None:
    kind = event["type"]
    if kind == "run_started":
        cfg = event["config"]
        print(f"benchmark {event['run_id']}: {event['total_trials']} trials, "
              f"model={cfg['model']} provider={cfg['provider']} arms={cfg['arms']}", flush=True)
    elif kind == "trial_started":
        print(f"[{event['index']}/{event['total_trials']}] {event['task_id']} · {event['agent']} "
              f"(trial {event['trial']})", flush=True)
    elif kind == "step":
        step = event["step"]
        print(f"      step {step['step']:>2}: {json.dumps(step['action'], ensure_ascii=False)[:110]} "
              f"[{step['input_tokens']}+{step['output_tokens']} tok, {step['latency_ms']} ms]", flush=True)
    elif kind == "trial_finished":
        t = event["trial"]
        verdict = "PASS" if t["success"] else f"FAIL ({t['final_step']})"
        print(f"   -> {verdict}  {t['steps']} steps, {t['total_tokens']} tok, {t['latency_s']:.1f}s"
              + (f"  {t['failure_reason'][:90]}" if t["failure_reason"] and not t["success"] else ""),
              flush=True)


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # rupee signs and Hindi on Windows consoles
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(prog="python -m backend.bench", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run the benchmark and save results")
    run.add_argument("--suite", choices=["fixtures", "live"], default="fixtures")
    run.add_argument("--provider", choices=PROVIDERS, default="model")
    run.add_argument("--arms", nargs="+", choices=list(ARMS), default=list(ARMS))
    run.add_argument("--trials", type=int, default=1)
    run.add_argument("--tasks", nargs="+", default=[], metavar="TASK_ID")
    run.add_argument("--model", default="", help="model id (default: BENCH_MODEL)")
    run.add_argument("--baseline-coords", choices=["pixels", "norm1000"], default="",
                     help="coordinate convention of the vision model (default: BASELINE_COORDS)")
    run.add_argument("--cascade", action="store_true", help="let the DOM agent use the model cascade")
    run.add_argument("--no-summarization", action="store_true")
    run.add_argument("--trial-timeout", type=float, default=600.0, metavar="SECONDS")
    run.add_argument("--headed", action="store_true", help="show the browser window")
    run.add_argument("--results-dir", type=Path, default=None)
    run.add_argument("-v", "--verbose", action="store_true")

    report = sub.add_parser("report", help="print a Markdown report for a saved run")
    report.add_argument("path", nargs="?", type=Path, default=None)

    args = parser.parse_args(argv)
    settings = get_settings()

    if args.command == "report":
        doc = json.loads(args.path.read_text(encoding="utf-8")) if args.path else load_latest(settings.results_dir)
        if doc is None:
            print("no saved benchmark run found", file=sys.stderr)
            return 1
        print(render_markdown(doc))
        return 0

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    config = BenchConfig(
        suite=args.suite, provider=args.provider, arms=args.arms, trials=args.trials,
        task_ids=args.tasks, model=args.model, cascade=args.cascade,
        baseline_coords=args.baseline_coords,
        summarization=not args.no_summarization, trial_timeout_s=args.trial_timeout,
        headed=args.headed,
    )
    try:
        doc = asyncio.run(run_benchmark(config, emit=_print_event, results_dir=args.results_dir))
    except ModelNotConfiguredError as exc:
        print(f"error: {exc}\n(use --provider scripted to self-test the harness without a model)",
              file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print("\n" + render_markdown(doc))
    print(f"\nsaved: {doc['results_path']}")
    return 0 if doc["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
