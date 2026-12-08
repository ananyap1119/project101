"""Benchmark runner.

Runs every (task × agent × trial) sequentially — one browser at a time, so
latency numbers are not distorted by contention — and emits an event after
every step and every trial. The CLI prints those events; the API relays them
over SSE to the dashboard. The finished run is written to
``results/bench-<run_id>.json`` and mirrored to ``results/latest.json``.

Both agents get the same model, the same step budget, the same guardrails and
the same checker, and neither gets scripted site-specific help.
"""
from __future__ import annotations

import asyncio
import json
import logging
import platform
import statistics
import subprocess
import time
import uuid
from collections.abc import Awaitable, Callable
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from backend.agents.base import AgentResult, BrowserAgent
from backend.agents.baseline import BaselineAgent
from backend.agents.optimized import Flags, OptimizedAgent
from backend.bench.scripted import ReplayPolicy
from backend.bench.server import serve_fixtures
from backend.bench.tasks import BenchTask, load_suite
from backend.config import ROOT, Settings, get_settings
from backend.instrumentation.meter import RunMeter
from backend.models.llm import ChatClient
from backend.models.router import ModelRouter

log = logging.getLogger(__name__)

SCHEMA_VERSION = 1
ARMS: dict[str, str] = {
    "baseline": "Screenshot baseline — viewport screenshot in, pixel coordinates out",
    "optimized": "DOM-grounded — numbered element list + page text in, element numbers out",
}
PROVIDERS = ("model", "scripted")

Emit = Callable[[dict[str, Any]], Awaitable[None]]


@dataclass
class BenchConfig:
    suite: str = "fixtures"
    provider: str = "model"  # "model" = real LLM calls; "scripted" = harness self-test
    arms: list[str] = field(default_factory=lambda: list(ARMS))
    trials: int = 1
    task_ids: list[str] = field(default_factory=list)  # empty = whole suite
    model: str = ""  # empty = settings.bench_model
    baseline_coords: str = ""  # empty = settings.baseline_coords ("pixels" | "norm1000")
    summarization: bool = True
    cascade: bool = False
    trial_timeout_s: float = 600.0
    headed: bool = False

    def validate(self) -> None:
        if self.provider not in PROVIDERS:
            raise ValueError(f"provider must be one of {PROVIDERS}")
        unknown = [arm for arm in self.arms if arm not in ARMS]
        if unknown or not self.arms:
            raise ValueError(f"arms must be a non-empty subset of {list(ARMS)}")
        if not 1 <= self.trials <= 20:
            raise ValueError("trials must be between 1 and 20")


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT, capture_output=True, text=True, timeout=5, check=False,
        )
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _environment() -> dict[str, str]:
    def version(package: str) -> str:
        try:
            return metadata.version(package)
        except metadata.PackageNotFoundError:
            return "unknown"

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "playwright": version("playwright"),
        "git_commit": _git_commit(),
    }


# ── aggregation ───────────────────────────────────────────────────────────────


def _mean(values: list[float]) -> float | None:
    return round(statistics.fmean(values), 4) if values else None


def _median(values: list[float]) -> float | None:
    return round(statistics.median(values), 4) if values else None


def summarise(trials: list[dict[str, Any]], arms: list[str]) -> dict[str, Any]:
    """Aggregate trial rows per agent; safe to call on a partial run."""
    per_agent: dict[str, Any] = {}
    for arm in arms:
        rows = [t for t in trials if t["agent"] == arm]
        if not rows:
            continue
        costs = [t["cost_usd"] for t in rows if t["cost_usd"] is not None]
        wins = [t for t in rows if t["success"]]
        per_agent[arm] = {
            "trials": len(rows),
            "successes": len(wins),
            "completion_rate": round(len(wins) / len(rows), 4),
            "latency_s_mean": _mean([t["latency_s"] for t in rows]),
            "latency_s_median": _median([t["latency_s"] for t in rows]),
            "latency_s_mean_successful": _mean([t["latency_s"] for t in wins]),
            "steps_mean": _mean([t["steps"] for t in rows]),
            "input_tokens_mean": _mean([t["input_tokens"] for t in rows]),
            "output_tokens_mean": _mean([t["output_tokens"] for t in rows]),
            "total_tokens_mean": _mean([t["total_tokens"] for t in rows]),
            "total_tokens_sum": sum(t["total_tokens"] for t in rows),
            # Cost is reported only when every trial could be priced.
            "cost_usd_mean": _mean(costs) if len(costs) == len(rows) else None,
            "cost_usd_sum": round(sum(costs), 6) if len(costs) == len(rows) else None,
        }

    comparison: dict[str, Any] = {}
    base, opt = per_agent.get("baseline"), per_agent.get("optimized")
    if base and opt:
        def ratio(key: str) -> float | None:
            a, b = base.get(key), opt.get(key)
            return round(a / b, 2) if a and b else None

        comparison = {
            "note": "baseline ÷ optimized, over all trials (successful or not)",
            "tokens_ratio": ratio("total_tokens_mean"),
            "latency_ratio": ratio("latency_s_mean"),
            "cost_ratio": ratio("cost_usd_mean"),
            "completion_rate_delta": round(opt["completion_rate"] - base["completion_rate"], 4),
        }
    return {"per_agent": per_agent, "comparison": comparison}


def _by_task(trials: list[dict[str, Any]]) -> list[dict[str, Any]]:
    table: dict[str, dict[str, Any]] = {}
    for t in trials:
        row = table.setdefault(t["task_id"], {"task_id": t["task_id"], "site": t["site"], "agents": {}})
        cell = row["agents"].setdefault(t["agent"], {"trials": 0, "successes": 0, "tokens": [], "latency": []})
        cell["trials"] += 1
        cell["successes"] += int(t["success"])
        cell["tokens"].append(t["total_tokens"])
        cell["latency"].append(t["latency_s"])
    for row in table.values():
        for cell in row["agents"].values():
            cell["total_tokens_mean"] = _mean(cell.pop("tokens"))
            cell["latency_s_mean"] = _mean(cell.pop("latency"))
    return list(table.values())


# ── running ───────────────────────────────────────────────────────────────────


def _build_agent(
    arm: str,
    task: BenchTask,
    config: BenchConfig,
    settings: Settings,
    client: ChatClient | None,
    model: str,
    meter: RunMeter,
    on_step: Callable[[dict[str, Any]], Awaitable[None]],
) -> BrowserAgent:
    scripted = ReplayPolicy(task) if config.provider == "scripted" else None
    if arm == "baseline":
        return BaselineAgent(
            meter, client=client, model=model, settings=settings, scripted=scripted, on_step=on_step,
            coordinate_space=config.baseline_coords or settings.baseline_coords,
        )
    router = None
    if scripted is None:
        # Pin every tier to the benchmark model unless the cascade is being measured.
        router = ModelRouter(
            client, settings=settings, single_model=None if config.cascade else model
        )
    return OptimizedAgent(
        meter,
        flags=Flags(summarization=config.summarization, cascade=config.cascade),
        router=router,
        settings=settings,
        scripted=scripted,
        on_step=on_step,
    )


def _trial_row(task: BenchTask, arm: str, trial: int, result: AgentResult) -> dict[str, Any]:
    return {
        "task_id": task.id,
        "site": task.site,
        "language": task.language,
        "agent": arm,
        "trial": trial,
        "success": result.success,
        "final_step": result.final_step,
        "failure_reason": result.failure_reason,
        "steps": result.steps,
        "model_calls": result.model_calls,
        "latency_s": result.elapsed_seconds,
        "model_latency_s": round(result.model_latency_ms / 1000, 2),
        "input_tokens": result.total_input_tokens,
        "output_tokens": result.total_output_tokens,
        "total_tokens": result.total_input_tokens + result.total_output_tokens,
        "cost_usd": result.total_cost_usd,
        "answer": result.answer,
        "trajectory": result.trajectory,
    }


async def run_benchmark(
    config: BenchConfig,
    *,
    emit: Emit | None = None,
    settings: Settings | None = None,
    results_dir: Path | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Run the benchmark and return (and save) the results document."""
    config.validate()
    settings = settings or get_settings()
    suite_meta, tasks = load_suite(config.suite)
    if config.task_ids:
        known = {task.id for task in tasks}
        missing = [task_id for task_id in config.task_ids if task_id not in known]
        if missing:
            raise ValueError(f"unknown task ids: {missing}")
        tasks = [task for task in tasks if task.id in config.task_ids]

    scripted = config.provider == "scripted"
    if scripted and config.suite != "fixtures":
        raise ValueError("the scripted provider only works with the fixtures suite")
    model = "scripted" if scripted else (config.model or settings.bench_model)
    client = None if scripted else ChatClient(settings)  # raises if no endpoint is configured

    run_id = run_id or datetime.now(UTC).strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    started_at = datetime.now(UTC)
    seq = 0

    async def send(kind: str, **data: Any) -> None:
        nonlocal seq
        seq += 1
        if emit is not None:
            await emit({"type": kind, "run_id": run_id, "seq": seq, "ts": time.time(), **data})

    document: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "status": "running",
        "started_at": started_at.isoformat(timespec="seconds"),
        "suite": suite_meta,
        "config": {
            **asdict(config),
            "model": model,
            "baseline_coords": config.baseline_coords or settings.baseline_coords,
            "llm_host": "" if scripted else (urlparse(settings.llm_base_url).hostname or ""),
            "task_ids": [task.id for task in tasks],
        },
        "environment": _environment(),
        "tasks": [
            {"id": t.id, "site": t.site, "language": t.language, "title": t.title, "goal": t.goal}
            for t in tasks
        ],
        "arms": {arm: ARMS[arm] for arm in config.arms},
        "trials": [],
    }
    total = len(tasks) * len(config.arms) * config.trials
    await send("run_started", config=document["config"], tasks=document["tasks"],
               arms=document["arms"], total_trials=total, suite=suite_meta)

    trials: list[dict[str, Any]] = document["trials"]
    out_dir = results_dir or settings.results_dir
    try:
        with ExitStack() as stack:
            base_url = stack.enter_context(serve_fixtures()) if config.suite == "fixtures" else ""
            index = 0
            for trial in range(1, config.trials + 1):
                for task in tasks:
                    for arm in config.arms:
                        index += 1
                        run_task = task.model_copy(update={"base_url": base_url, "headed": config.headed})
                        ident = {"task_id": task.id, "agent": arm, "trial": trial}
                        await send("trial_started", index=index, total_trials=total, **ident)

                        async def on_step(record: dict[str, Any], _ident: dict = ident) -> None:
                            await send("step", **_ident, step=record)

                        meter = RunMeter(f"{run_id}:{task.id}:{arm}:{trial}")
                        agent = _build_agent(arm, run_task, config, settings, client, model, meter, on_step)
                        try:
                            result = await asyncio.wait_for(agent.run(run_task), config.trial_timeout_s)
                        except TimeoutError:
                            result = AgentResult(
                                agent=arm, success=False, elapsed_seconds=config.trial_timeout_s,
                                final_step="timeout",
                                failure_reason=f"trial exceeded {config.trial_timeout_s:.0f}s",
                            )
                        row = _trial_row(task, arm, trial, result)
                        trials.append(row)
                        _save_partial(document, out_dir)  # a crash must not lose finished trials
                        await send(
                            "trial_finished", index=index, total_trials=total,
                            trial={k: v for k, v in row.items() if k != "trajectory"},
                            summary=summarise(trials, config.arms),
                        )
        document["status"] = "completed"
    except asyncio.CancelledError:
        document["status"] = "cancelled"
        raise
    except Exception as exc:
        document["status"] = "failed"
        document["error"] = f"{type(exc).__name__}: {exc}"
        log.exception("benchmark run failed")
    finally:
        if client is not None:
            await client.aclose()
        document["finished_at"] = datetime.now(UTC).isoformat(timespec="seconds")
        document["summary"] = summarise(trials, config.arms)
        document["by_task"] = _by_task(trials)
        path = save_results(document, out_dir)
        document["results_path"] = str(path)
        # Shielded so a cancelled run still tells its subscribers that it ended.
        await asyncio.shield(
            send("run_finished", status=document["status"], error=document.get("error", ""),
                 summary=document["summary"], by_task=document["by_task"], results_path=str(path))
        )
    return document


# ── persistence ───────────────────────────────────────────────────────────────


def _partial_path(document: dict[str, Any], results_dir: Path) -> Path:
    return results_dir / f"partial-{document['run_id']}.json"


def _save_partial(document: dict[str, Any], results_dir: Path) -> None:
    """Checkpoint an in-flight run (status ``running``); replaced by the final file."""
    results_dir.mkdir(parents=True, exist_ok=True)
    _partial_path(document, results_dir).write_text(
        json.dumps(document, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def save_results(document: dict[str, Any], results_dir: Path) -> Path:
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / f"bench-{document['run_id']}.json"
    payload = json.dumps(document, ensure_ascii=False, indent=2)
    path.write_text(payload, encoding="utf-8")
    (results_dir / "latest.json").write_text(payload, encoding="utf-8")
    _partial_path(document, results_dir).unlink(missing_ok=True)
    return path


PUBLISHED_DIR = ROOT / "docs" / "benchmarks"


def list_results(results_dir: Path) -> list[Path]:
    """Saved runs, newest first: local ``results/`` then the committed ``docs/benchmarks/``."""
    found: list[Path] = []
    for folder in (results_dir, PUBLISHED_DIR):
        if folder.is_dir():
            found.extend(sorted(folder.glob("bench-*.json"), key=lambda p: p.stat().st_mtime, reverse=True))
    return found


def load_latest(results_dir: Path) -> dict[str, Any] | None:
    for path in list_results(results_dir):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
    return None
