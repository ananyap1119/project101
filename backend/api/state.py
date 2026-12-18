"""In-memory registries for live runs and benchmark event streams."""
from __future__ import annotations

import asyncio
import json
from collections import OrderedDict
from collections.abc import AsyncIterator
from typing import Any

from backend.instrumentation.meter import RunMeter

MAX_RETAINED_RUNS = 50


class RunRegistry:
    """Live agent runs, bounded so a long-lived server does not grow without limit."""

    def __init__(self) -> None:
        self._runs: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._meters: dict[str, RunMeter] = {}
        self._tasks: set[asyncio.Task] = set()

    def add(self, run_id: str, info: dict[str, Any], meter: RunMeter) -> None:
        self._runs[run_id] = info
        self._meters[run_id] = meter
        finished = [rid for rid, run in self._runs.items() if run.get("status") != "running"]
        while len(self._runs) > MAX_RETAINED_RUNS and finished:
            stale = finished.pop(0)
            self._runs.pop(stale, None)
            self._meters.pop(stale, None)

    def get(self, run_id: str) -> dict[str, Any] | None:
        return self._runs.get(run_id)

    def meter(self, run_id: str) -> RunMeter | None:
        return self._meters.get(run_id)

    def spawn(self, coro: Any) -> asyncio.Task:
        """Start a background task and keep a reference so it is not garbage-collected."""
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task


class EventLog:
    """Append-only event list that late subscribers can replay, then follow."""

    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []
        self.closed = False
        self._subscribers: list[asyncio.Queue[dict[str, Any] | None]] = []

    async def publish(self, event: dict[str, Any]) -> None:
        self.events.append(event)
        for queue in list(self._subscribers):
            await queue.put(event)

    async def close(self) -> None:
        self.closed = True
        for queue in list(self._subscribers):
            await queue.put(None)

    async def stream(self) -> AsyncIterator[dict[str, Any]]:
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        self._subscribers.append(queue)
        # No await between subscribing and taking the snapshot, so every event is
        # either in the snapshot or will arrive on the queue — never both.
        snapshot, already_closed = list(self.events), self.closed
        try:
            for event in snapshot:
                yield event
            if already_closed:
                return
            while (event := await queue.get()) is not None:
                yield event
        finally:
            self._subscribers.remove(queue)


def sse(event_type: str, payload: dict[str, Any]) -> str:
    return f"event: {event_type}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
