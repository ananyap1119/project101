"""The live (voice / /run) paths cannot be exercised without keys and real sites,
but everything up to the first network call can: request → task, intent → task,
model selection, and the rule that scripted site help is opt-in."""
from __future__ import annotations

import asyncio

import pytest
from fastapi import HTTPException

from backend.agents import site_helpers
from backend.agents.optimized import Flags
from backend.api.runs import RunRequest, _task_from_request, build_optimized_agent
from backend.bench.tasks import load_suite
from backend.config import get_settings
from backend.instrumentation.meter import RunMeter
from backend.models.router import ModelRouter
from backend.models.sarvam import SarvamClient, SarvamNotConfiguredError
from backend.models.sarvam_router import SarvamActionRouter
from backend.tasks.ntes import NTESTask
from backend.voice.intents import build_task_from_intent, clarification_for


@pytest.mark.parametrize(
    ("payload", "task_name"),
    [
        ({"task": "ntes", "train_number": "12627"}, "ntes"),
        ({"task": "railway_journey", "travel_date": "2026-12-25"}, "railway_journey"),
        ({"task": "blinkit", "product": "eggs"}, "blinkit"),
        ({"task": "blinkit_planner", "question": "pasta",
          "grocery_items": [{"name": "Pasta", "search_query": "penne pasta"}]}, "blinkit_planner"),
        ({"task": "shopping_orders", "platform": "amazon", "shopping_action": "cart"}, "shopping_orders"),
        ({"task": "weather", "city": "Mysuru"}, "weather"),
    ],
)
def test_every_run_request_builds_a_task(payload: dict, task_name: str) -> None:
    task = _task_from_request(RunRequest(**payload))
    assert task.name == task_name
    assert task.start_url.startswith("https://")
    assert task.objective


def test_unknown_values_fall_back_or_404() -> None:
    task = _task_from_request(RunRequest(task="shopping_orders", platform="ebay", shopping_action="buy"))
    assert (task.platform, task.action) == ("all", "orders")
    with pytest.raises(HTTPException) as err:
        _task_from_request(RunRequest(task="book_ticket"))
    assert err.value.status_code == 404


@pytest.mark.parametrize(
    ("intent", "task_name"),
    [
        ({"task": "train_status", "train_number": "1 2 6 2 7"}, "ntes"),
        ({"task": "train_search", "origin": "Bengaluru", "destination": "Chennai",
          "travel_date": "2026-12-25"}, "railway_journey"),
        ({"task": "shopping_orders", "shopping_query": "what is in my cart"}, "shopping_orders"),
        ({"task": "weather", "city": "Pune"}, "weather"),
        ({"task": "cricket", "cricket_query": "India vs Australia"}, "cricket"),
        ({"task": "blinkit", "product": "bread"}, "blinkit"),
    ],
)
def test_intents_become_tasks(intent: dict, task_name: str) -> None:
    task = build_task_from_intent(intent)
    assert task is not None and task.name == task_name


def test_incomplete_intents_ask_for_clarification_instead_of_guessing() -> None:
    assert build_task_from_intent({"task": "train_status", "train_number": "12"}) is None
    assert build_task_from_intent({"task": "train_search", "origin": "Bengaluru"}) is None
    assert build_task_from_intent({"task": "blinkit_planner", "grocery_items": []}) is None
    assert build_task_from_intent({"task": "unknown"}) is None
    assert "4-5 digit" in clarification_for("train_status", {"train_number": ""})
    assert "origin" in clarification_for("train_search", {})


def test_cart_query_is_not_reinterpreted_as_orders() -> None:
    task = build_task_from_intent({"task": "shopping_orders", "shopping_query": "show my cart"})
    assert task.action == "cart" and task.allow_manual_login


def test_agent_uses_whichever_model_endpoint_is_configured(monkeypatch) -> None:
    meter = RunMeter("t")
    with pytest.raises(HTTPException) as err:
        build_optimized_agent(meter, get_settings(), Flags())
    assert err.value.status_code == 503

    monkeypatch.setenv("SARVAM_API_KEY", "test-sarvam-key")
    agent = build_optimized_agent(meter, get_settings(), Flags(cascade=True))
    assert isinstance(agent.router, SarvamActionRouter)
    assert agent.flags.cascade is False  # a single text tier has nothing to escalate to

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-llm-key")
    agent = build_optimized_agent(meter, get_settings(), Flags(cascade=True))
    assert isinstance(agent.router, ModelRouter) and agent.flags.cascade is True


def test_voice_client_refuses_to_fake_it_without_a_key() -> None:
    with pytest.raises(SarvamNotConfiguredError):
        SarvamClient(get_settings())


def test_scripted_site_help_is_opt_in_and_never_used_by_the_benchmark() -> None:
    live = NTESTask()
    assert site_helpers.enabled(live)

    for suite in ("fixtures", "live"):
        for task in load_suite(suite)[1]:
            assert not site_helpers.enabled(task)

    bench_task = load_suite("fixtures")[1][0]
    # With help disabled these return immediately without touching the page (None here).
    preflight = asyncio.run(site_helpers.run_preflight(None, bench_task))
    assert preflight.page_text == [] and preflight.route_log == []
    assert asyncio.run(site_helpers.extra_page_text(None, bench_task)) == ""
    action = {"action": "type", "n": 1, "text": "anything"}
    assert asyncio.run(site_helpers.adjust_action(None, bench_task, action, None)) is action


def test_ntes_success_needs_the_train_number_and_a_status_phrase() -> None:
    task = NTESTask(train_number="12627")
    assert not task.success("National Train Enquiry System. Spot your train. Running status.")
    assert task.success("12627 Karnataka Express. Departed from Itarsi Jn. Delay 12 min.")
