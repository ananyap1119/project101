"""Per-run usage meter with fan-out to SSE subscribers.

Each agent publishes one ``usage`` event per step (cumulative tokens and cost,
plus that step's latency). ``GET /stream/{run_id}`` replays the trace and then
follows live events until ``done``.
"""
from __future__ import annotations

import asyncio
import json
import time
from typing import Literal

from pydantic import BaseModel, Field


class BudgetExceededError(RuntimeError):
    """Raised when cumulative spend exceeds the run's budget cap."""


class MeterEvent(BaseModel):
    run_id: str
    agent: str
    event: Literal["usage", "agent_complete", "error", "done"] = "usage"
    input_tokens: int = 0
    output_tokens: int = 0
    cumulative_cost_inr: float = 0.0
    elapsed_seconds: float = 0.0
    current_step: str = "queued"
    current_model: str = "none"
    latency_ms: int = 0
    detail: str | None = None
    created_at: float = Field(default_factory=time.time)

    def to_sse(self) -> str:
        return f"event: {self.event}\ndata: {json.dumps(self.model_dump())}\n\n"


class RunMeter:
    def __init__(self, run_id: str, budget_cap_inr: float | None = None) -> None:
        self.run_id = run_id
        self.started_at = time.perf_counter()
        self.trace: list[MeterEvent] = []
        self.closed = False
        self._subscribers: list[asyncio.Queue[MeterEvent]] = []
        self._totals: dict[str, dict[str, float]] = {}
        self._budget_cap_inr = budget_cap_inr

    # ── subscription ──────────────────────────────────────────────────────────

    def subscribe(self) -> asyncio.Queue[MeterEvent]:
        queue: asyncio.Queue[MeterEvent] = asyncio.Queue()
        self._subscribers.append(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue[MeterEvent]) -> None:
        if queue in self._subscribers:
            self._subscribers.remove(queue)

    # ── accounting ────────────────────────────────────────────────────────────

    @property
    def total_cost_inr(self) -> float:
        return sum(v["cost_inr"] for v in self._totals.values())

    def elapsed(self) -> float:
        return round(time.perf_counter() - self.started_at, 2)

    async def publish_model_usage(
        self,
        *,
        agent: str,
        current_step: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        latency_ms: int,
        cost_inr: float,
    ) -> MeterEvent:
        totals = self._totals.setdefault(
            agent, {"input_tokens": 0.0, "output_tokens": 0.0, "cost_inr": 0.0}
        )
        totals["input_tokens"] += input_tokens
        totals["output_tokens"] += output_tokens
        totals["cost_inr"] += cost_inr

        # Publish first so the step that tripped the cap is still visible.
        event = await self.publish(
            MeterEvent(
                run_id=self.run_id,
                agent=agent,
                event="usage",
                input_tokens=int(totals["input_tokens"]),
                output_tokens=int(totals["output_tokens"]),
                cumulative_cost_inr=round(totals["cost_inr"], 4),
                elapsed_seconds=self.elapsed(),
                current_step=current_step,
                current_model=model,
                latency_ms=latency_ms,
            )
        )
        if self._budget_cap_inr is not None and self.total_cost_inr > self._budget_cap_inr:
            raise BudgetExceededError(
                f"Budget cap ₹{self._budget_cap_inr:.0f} exceeded "
                f"(spent ₹{self.total_cost_inr:.2f})"
            )
        return event

    async def publish(self, event: MeterEvent) -> MeterEvent:
        self.trace.append(event)
        for subscriber in list(self._subscribers):
            await subscriber.put(event)
        return event

    async def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        await self.publish(
            MeterEvent(
                run_id=self.run_id,
                agent="system",
                event="done",
                elapsed_seconds=self.elapsed(),
                current_step="done",
            )
        )
