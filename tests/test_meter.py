import asyncio
import json

import pytest

from backend.instrumentation.meter import BudgetExceededError, RunMeter


def test_usage_events_are_cumulative_per_agent_and_reach_subscribers() -> None:
    async def scenario() -> None:
        meter = RunMeter("run-1")
        queue = meter.subscribe()
        for tokens in (100, 250):
            await meter.publish_model_usage(agent="baseline", current_step="s", model="m",
                                            input_tokens=tokens, output_tokens=10, latency_ms=5, cost_inr=0.5)
        await meter.publish_model_usage(agent="optimized", current_step="s", model="m",
                                        input_tokens=40, output_tokens=4, latency_ms=5, cost_inr=0.1)
        await meter.close()
        await meter.close()  # idempotent

        events = [queue.get_nowait() for _ in range(queue.qsize())]
        assert [e.event for e in events] == ["usage", "usage", "usage", "done"]
        assert (events[1].input_tokens, events[1].output_tokens) == (350, 20)
        assert events[1].cumulative_cost_inr == 1.0
        assert events[2].input_tokens == 40
        assert meter.total_cost_inr == pytest.approx(1.1)

        frame = events[0].to_sse()
        assert frame.startswith("event: usage\ndata: ") and frame.endswith("\n\n")
        assert json.loads(frame.split("data: ", 1)[1])["run_id"] == "run-1"

    asyncio.run(scenario())


def test_budget_cap_raises_after_publishing_the_offending_step() -> None:
    async def scenario() -> None:
        meter = RunMeter("run-2", budget_cap_inr=1.0)
        await meter.publish_model_usage(agent="a", current_step="s", model="m", input_tokens=1,
                                        output_tokens=1, latency_ms=1, cost_inr=0.9)
        with pytest.raises(BudgetExceededError):
            await meter.publish_model_usage(agent="a", current_step="s", model="m", input_tokens=1,
                                            output_tokens=1, latency_ms=1, cost_inr=0.2)
        assert len(meter.trace) == 2

    asyncio.run(scenario())
