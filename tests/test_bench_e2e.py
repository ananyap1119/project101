"""End-to-end tests: real Chromium, real fixture sites, both agents.

No model is called. Either the scripted replay policy drives the agents, or a
mocked HTTP transport plays the part of the model endpoint.
"""
from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from backend.agents.baseline import BaselineAgent
from backend.agents.optimized import Flags, OptimizedAgent
from backend.bench.runner import BenchConfig, run_benchmark
from backend.bench.scripted import ReplayPolicy
from backend.bench.server import serve_fixtures
from backend.bench.tasks import load_suite
from backend.config import get_settings
from backend.instrumentation.meter import RunMeter
from backend.models.llm import ChatClient
from backend.models.router import ModelRouter

pytestmark = pytest.mark.usefixtures("chromium")


def _task(task_id: str, base_url: str, **updates):
    task = next(t for t in load_suite("fixtures")[1] if t.id == task_id)
    return task.model_copy(update={"base_url": base_url, **updates})


def test_scripted_run_solves_every_task_with_both_agents(tmp_path) -> None:
    events: list[dict] = []

    async def emit(event: dict) -> None:
        events.append(event)

    doc = asyncio.run(
        run_benchmark(BenchConfig(provider="scripted"), emit=emit, results_dir=tmp_path)
    )

    assert doc["status"] == "completed"
    assert len(doc["trials"]) == 16
    failed = [(t["task_id"], t["agent"], t["failure_reason"]) for t in doc["trials"] if not t["success"]]
    assert failed == []
    for agent in ("baseline", "optimized"):
        stats = doc["summary"]["per_agent"][agent]
        assert stats["completion_rate"] == 1.0 and stats["trials"] == 8
        assert stats["total_tokens_sum"] == 0 and stats["cost_usd_mean"] is None

    # The event stream is what the dashboard renders: check its shape and order.
    kinds = [e["type"] for e in events]
    assert kinds[0] == "run_started" and kinds[-1] == "run_finished"
    assert kinds.count("trial_started") == kinds.count("trial_finished") == 16
    assert kinds.count("step") == sum(t["steps"] for t in doc["trials"])
    assert [e["seq"] for e in events] == list(range(1, len(events) + 1))

    saved = json.loads((tmp_path / "latest.json").read_text(encoding="utf-8"))
    assert saved["run_id"] == doc["run_id"] and saved["summary"] == doc["summary"]
    assert (tmp_path / f"bench-{doc['run_id']}.json").is_file()


@pytest.mark.parametrize("agent_cls", [BaselineAgent, OptimizedAgent])
def test_checkout_click_is_blocked_before_it_reaches_the_page(agent_cls) -> None:
    """An agent that tries to buy is stopped by the guardrail, and the trial fails."""

    async def scenario():
        with serve_fixtures() as base_url:
            task = _task("shop_cart_stop", base_url, script=[
                {"type": "#search-box", "text": "USB-C Cable 2m"},
                {"click": "#search-button"},
                {"click": "#add-cable-2m"},
                {"click": "#nav-cart"},
                {"click": "#proceed-to-buy"},
                {"done": "Ordered. Subtotal ₹399."},
            ])
            agent = agent_cls(RunMeter("t"), scripted=ReplayPolicy(task))
            return await agent.run(task)

    result = asyncio.run(scenario())
    assert not result.success
    assert result.final_step == "guardrail_blocked"
    assert "purchase control refused" in result.failure_reason
    assert result.steps == 5  # stopped at the forbidden click; "done" never ran


def test_wrong_answer_fails_even_when_the_agent_says_done() -> None:
    async def scenario():
        with serve_fixtures() as base_url:
            task = _task("rail_status_en", base_url)
            task = task.model_copy(update={"script": [*task.script[:-1], {"done": "It is on time."}]})
            return await OptimizedAgent(RunMeter("t"), scripted=ReplayPolicy(task)).run(task)

    result = asyncio.run(scenario())
    assert not result.success and result.final_step == "done_step_3"


def _model_endpoint(replies: list[str]):
    """A fake /chat/completions that returns ``replies`` in order with fixed usage."""
    requests: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        content = replies[min(len(requests), len(replies)) - 1]
        return httpx.Response(200, json={
            "choices": [{"message": {"content": content}}],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 20},
        })

    return handler, requests


def test_dom_agent_with_a_model_endpoint_counts_tokens_and_sends_no_images(monkeypatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    handler, requests = _model_endpoint([
        '{"action":"type","n":3,"text":"12164","thought":"enter the number"}',
        '```json\n{"action":"click","n":4}\n```',
        '{"action":"done","answer":"Last reported at Itarsi Jn, running late by 18 minutes"}',
    ])

    async def scenario():
        settings = get_settings()
        client = ChatClient(settings, transport=httpx.MockTransport(handler))
        router = ModelRouter(client, settings=settings, single_model="test/model")
        with serve_fixtures() as base_url:
            agent = OptimizedAgent(RunMeter("t"), flags=Flags(summarization=True, cascade=False),
                                   router=router, settings=settings)
            return await agent.run(_task("rail_status_en", base_url))

    result = asyncio.run(scenario())
    assert result.success, result.failure_reason
    assert (result.steps, result.model_calls) == (3, 3)
    assert (result.total_input_tokens, result.total_output_tokens) == (3000, 60)
    assert result.total_cost_usd is None  # "test/model" has no known price: never guessed
    first_prompt = requests[0]["messages"][-1]["content"]
    assert isinstance(first_prompt, str)  # text only — no screenshot on the default tier
    assert 'placeholder="Enter 5-digit train number"' in first_prompt
    assert "Itarsi" in requests[2]["messages"][-1]["content"]  # the result is visible as text


def test_baseline_with_a_model_endpoint_sends_screenshots_and_clicks_pixels(monkeypatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("LLM_PRICE_IN_USD_PER_MTOK", "1.0")
    monkeypatch.setenv("LLM_PRICE_OUT_USD_PER_MTOK", "2.0")

    async def scenario():
        settings = get_settings()
        with serve_fixtures() as base_url:
            task = _task("shop_orders", base_url)
            # Find where the "Orders" link is, the way a vision model would have to.
            from backend.browser.session import open_browser
            async with open_browser() as session:
                await session.goto(task.start_url)
                box = await session.page.locator("#nav-orders").bounding_box()
            x, y = round(box["x"] + box["width"] / 2), round(box["y"] + box["height"] / 2)
            handler, requests = _model_endpoint([
                json.dumps({"action": "click", "x": x, "y": y}),
                json.dumps({"action": "wait"}),
                json.dumps({"action": "done", "answer": "Arriving tomorrow by 9 PM"}),
            ])
            client = ChatClient(settings, transport=httpx.MockTransport(handler))
            agent = BaselineAgent(RunMeter("t"), client=client, model="test/vision", settings=settings)
            return await agent.run(task), requests

    result, requests = asyncio.run(scenario())
    assert result.success, result.failure_reason
    assert (result.total_input_tokens, result.total_output_tokens) == (3000, 60)
    assert result.total_cost_usd == pytest.approx((3000 * 1.0 + 60 * 2.0) / 1e6)

    def images(request: dict) -> int:
        return sum(
            part["type"] == "image_url"
            for message in request["messages"] if isinstance(message["content"], list)
            for part in message["content"]
        )

    assert images(requests[0]) == 1
    assert images(requests[2]) == 2  # only the two most recent screenshots are kept
    assert sum(m["role"] == "user" for m in requests[2]["messages"]) == 3  # but all turns' text is


def test_model_error_and_missing_browser_become_failed_results_not_exceptions(monkeypatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")

    async def model_down():
        settings = get_settings()
        client = ChatClient(settings, transport=httpx.MockTransport(lambda r: httpx.Response(401, text="no")))
        with serve_fixtures() as base_url:
            agent = BaselineAgent(RunMeter("t"), client=client, model="m", settings=settings)
            return await agent.run(_task("shop_price", base_url))

    result = asyncio.run(model_down())
    assert (result.success, result.final_step) == (False, "model_error")
    assert "401" in result.failure_reason

    async def page_down():
        task = _task("shop_price", "http://127.0.0.1:9")  # nothing listens here
        return await OptimizedAgent(RunMeter("t"), scripted=ReplayPolicy(task)).run(task)

    result = asyncio.run(page_down())
    assert (result.success, result.final_step) == (False, "browser_error")
