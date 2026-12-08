"""Benchmark API: start a run, stream it live over SSE, read saved results."""
from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from backend.api.state import SSE_HEADERS, EventLog, sse
from backend.bench.runner import ARMS, BenchConfig, list_results, load_latest, run_benchmark
from backend.bench.tasks import load_suite
from backend.config import get_settings

log = logging.getLogger(__name__)
router = APIRouter(prefix="/bench", tags=["benchmark"])


class BenchRunRequest(BaseModel):
    suite: str = "fixtures"
    provider: str = "model"
    arms: list[str] = Field(default_factory=lambda: list(ARMS))
    trials: int = Field(default=1, ge=1, le=20)
    task_ids: list[str] = Field(default_factory=list)
    model: str = ""
    cascade: bool = False


class BenchManager:
    """Owns the single in-flight benchmark run and its event log."""

    def __init__(self) -> None:
        self.run_id: str | None = None
        self.log: EventLog | None = None
        self.task: asyncio.Task | None = None
        self._logs: dict[str, EventLog] = {}

    @property
    def running(self) -> bool:
        return self.task is not None and not self.task.done()

    def log_for(self, run_id: str) -> EventLog | None:
        return self._logs.get(run_id)

    def start(self, config: BenchConfig) -> str:
        run_id = datetime.now(UTC).strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:6]
        event_log = EventLog()
        self._logs = {run_id: event_log}  # keep only the latest run's stream in memory
        self.run_id, self.log = run_id, event_log

        async def runner() -> None:
            try:
                await run_benchmark(config, emit=event_log.publish, run_id=run_id)
            except Exception as exc:  # run_benchmark reports its own failures; this is a last resort
                log.exception("benchmark crashed")
                await event_log.publish(
                    {"type": "run_finished", "run_id": run_id, "status": "failed", "error": str(exc)}
                )
            finally:
                await event_log.close()

        self.task = asyncio.create_task(runner())
        return run_id


@router.get("/tasks")
async def bench_tasks(suite: str = "fixtures") -> dict[str, Any]:
    """The task set, the agents being compared, and whether a model is configured."""
    try:
        meta, tasks = load_suite(suite)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    settings = get_settings()
    return {
        "suite": meta,
        "tasks": [
            {"id": t.id, "site": t.site, "language": t.language, "title": t.title, "goal": t.goal}
            for t in tasks
        ],
        "arms": ARMS,
        "model_configured": settings.llm_configured,
        "model": settings.bench_model if settings.llm_configured else "",
    }


@router.post("/runs", status_code=202)
async def start_bench_run(request: BenchRunRequest, http: Request) -> dict[str, Any]:
    manager: BenchManager = http.app.state.bench
    if manager.running:
        raise HTTPException(status_code=409, detail=f"Benchmark {manager.run_id} is already running.")
    settings = get_settings()
    config = BenchConfig(
        suite=request.suite, provider=request.provider, arms=request.arms, trials=request.trials,
        task_ids=request.task_ids, model=request.model, cascade=request.cascade,
    )
    try:
        config.validate()
        load_suite(config.suite)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if config.provider == "model" and not settings.llm_configured:
        raise HTTPException(
            status_code=503,
            detail="No model configured. Set OPENROUTER_API_KEY or LLM_BASE_URL in .env, "
            "or run the scripted self-test instead.",
        )
    run_id = manager.start(config)
    return {"run_id": run_id, "status": "running", "stream": f"/bench/runs/{run_id}/stream"}


@router.get("/runs/active")
async def active_bench_run(http: Request) -> dict[str, Any]:
    manager: BenchManager = http.app.state.bench
    return {"run_id": manager.run_id if manager.running else None}


@router.get("/runs/{run_id}/stream")
async def stream_bench_run(run_id: str, http: Request) -> StreamingResponse:
    """SSE: every step and trial of a run, replayed from the start then followed live."""
    event_log = http.app.state.bench.log_for(run_id)
    if event_log is None:
        raise HTTPException(status_code=404, detail="Benchmark run not found")

    async def event_source():
        async for event in event_log.stream():
            yield sse(event["type"], event)

    return StreamingResponse(event_source(), media_type="text/event-stream", headers=SSE_HEADERS)


@router.get("/results/latest")
async def latest_results(include_trajectories: bool = False) -> dict[str, Any]:
    """The most recent saved run (falls back to the run committed under docs/benchmarks)."""
    document = load_latest(get_settings().results_dir)
    if document is None:
        raise HTTPException(status_code=404, detail="No benchmark has been run yet.")
    if not include_trajectories:
        document = {
            **document,
            "trials": [{k: v for k, v in t.items() if k != "trajectory"} for t in document["trials"]],
        }
    return document


@router.get("/results")
async def saved_results() -> dict[str, Any]:
    return {"results": [path.name for path in list_results(get_settings().results_dir)]}
