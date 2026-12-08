from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from backend.config import get_settings
from backend.models.llm import (
    ChatClient,
    ModelError,
    ModelNotConfiguredError,
    ModelResponse,
    to_openai_messages,
)
from backend.models.pricing import cost_usd
from backend.models.router import ModelRouter


def _client(handler, monkeypatch, **env: str) -> ChatClient:
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    return ChatClient(get_settings(), transport=httpx.MockTransport(handler))


def _reply(content: str, usage: dict) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}], "usage": usage})


def test_refuses_to_construct_without_an_endpoint() -> None:
    with pytest.raises(ModelNotConfiguredError):
        ChatClient(get_settings())


def test_local_endpoint_needs_no_key(monkeypatch) -> None:
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost:11434/v1")
    settings = get_settings()
    assert settings.llm_configured and settings.llm_is_local
    ChatClient(settings)


def test_tokens_come_from_usage_and_cost_from_the_price_table(monkeypatch) -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["auth"] = request.headers["authorization"]
        seen["body"] = json.loads(request.content)
        return _reply('{"action":"wait"}', {"prompt_tokens": 1000, "completion_tokens": 100})

    client = _client(handler, monkeypatch)
    resp = asyncio.run(client.chat(system="s", messages=[{"role": "user", "content": "u"}],
                                   model="qwen/qwen3-vl-235b-a22b-instruct", json_mode=True))
    assert (resp.input_tokens, resp.output_tokens) == (1000, 100)
    assert resp.cost_usd == pytest.approx((1000 * 0.2 + 100 * 0.88) / 1e6)
    assert resp.cost_inr == pytest.approx(resp.cost_usd * 85)
    assert seen["auth"] == "Bearer test-key"
    assert seen["body"]["response_format"] == {"type": "json_object"}
    assert seen["body"]["temperature"] == 0.0 and seen["body"]["seed"] == 42


def test_server_reported_cost_wins_and_unknown_models_are_unpriced(monkeypatch) -> None:
    client = _client(lambda r: _reply("x", {"prompt_tokens": 10, "completion_tokens": 1, "cost": 0.0123}), monkeypatch)
    resp = asyncio.run(client.chat(system="s", messages=[], model="some/unknown-model"))
    assert resp.cost_usd == 0.0123

    client = _client(lambda r: _reply("x", {"prompt_tokens": 10, "completion_tokens": 1}), monkeypatch)
    resp = asyncio.run(client.chat(system="s", messages=[], model="some/unknown-model"))
    assert resp.cost_usd is None and resp.cost_inr == 0.0
    assert cost_usd("some/unknown-model", 10, 1, get_settings()) is None


def test_retries_transient_errors_then_succeeds(monkeypatch) -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(503, text="overloaded")
        return _reply("ok", {"prompt_tokens": 1, "completion_tokens": 1})

    async def no_sleep(_: float) -> None: ...
    monkeypatch.setattr("backend.models.llm.asyncio.sleep", no_sleep)
    client = _client(handler, monkeypatch)
    assert asyncio.run(client.chat(system="s", messages=[], model="m")).text == "ok"
    assert calls["n"] == 3


def test_non_retryable_error_raises_model_error_once(monkeypatch) -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(401, text="bad key")

    client = _client(handler, monkeypatch)
    with pytest.raises(ModelError, match="401"):
        asyncio.run(client.chat(system="s", messages=[], model="m"))
    assert calls["n"] == 1


def test_json_mode_is_dropped_when_the_endpoint_rejects_it(monkeypatch) -> None:
    bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        bodies.append(body)
        if "response_format" in body:
            return httpx.Response(400, text="response_format is not supported")
        return _reply("ok", {"prompt_tokens": 1, "completion_tokens": 1})

    client = _client(handler, monkeypatch)
    assert asyncio.run(client.chat(system="s", messages=[], model="m", json_mode=True)).text == "ok"
    assert "response_format" in bodies[0] and "response_format" not in bodies[1]


def test_extra_body_is_merged(monkeypatch) -> None:
    bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return _reply("ok", {})

    client = _client(handler, monkeypatch, LLM_EXTRA_BODY='{"reasoning_effort": "none"}')
    asyncio.run(client.chat(system="s", messages=[], model="m"))
    assert bodies[0]["reasoning_effort"] == "none"


def test_image_blocks_become_openai_image_urls() -> None:
    messages = to_openai_messages("sys", [{"role": "user", "content": [
        {"type": "text", "text": "look"},
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "QUJD"}},
    ]}])
    assert messages[0] == {"role": "system", "content": "sys"}
    assert messages[1]["content"][1] == {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}}


def test_router_escalates_only_when_cascade_is_on(monkeypatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    router = ModelRouter(settings=get_settings())
    models = get_settings().cascade_models
    assert router.decide().model == models[0]
    assert router.decide(consecutive_failures=1).model == models[1]
    assert router.decide(consecutive_uncertain=2).model == models[1]
    vision = router.decide(consecutive_failures=2)
    assert vision.model == models[2] and vision.needs_vision and not vision.json_mode
    assert router.decide(dom_element_count=0).needs_vision
    assert router.decide(consecutive_failures=5).model == models[3]
    assert router.decide(cascade=False, consecutive_failures=5).model == models[0]
    assert router.stats.total == 7

    pinned = ModelRouter(settings=get_settings(), single_model="one/model")
    assert pinned.decide(consecutive_failures=3).model == "one/model"


def test_summariser_compresses_old_turns_and_reports_its_call() -> None:
    from backend.agents.summarizer import maybe_summarise

    class Cheap:
        async def cheap(self, *, system: str, user: str, max_tokens: int = 500) -> ModelResponse:
            return ModelResponse(text='{"progress": "typed the train number"}', model="m",
                                 input_tokens=50, output_tokens=9, latency_ms=5)

    turns = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"turn {i}"} for i in range(8)]
    unchanged, resp = asyncio.run(maybe_summarise(turns, 3, Cheap()))
    assert unchanged is turns and resp is None  # not due on step 3

    compact, resp = asyncio.run(maybe_summarise(turns, 4, Cheap()))
    assert resp is not None and resp.input_tokens == 50
    assert len(compact) == 4 and [t["role"] for t in compact] == ["user", "assistant"] * 2
    assert "typed the train number" in compact[0]["content"] and "turn 4" in compact[0]["content"]


def test_summariser_keeps_history_when_the_model_returns_junk() -> None:
    from backend.agents.summarizer import maybe_summarise

    class Junk:
        async def cheap(self, **_: object) -> ModelResponse:
            return ModelResponse(text="not json", model="m", input_tokens=5, output_tokens=2, latency_ms=1)

    turns = [{"role": "user", "content": str(i)} for i in range(8)]
    same, resp = asyncio.run(maybe_summarise(turns, 4, Junk()))
    assert same is turns and resp is not None
