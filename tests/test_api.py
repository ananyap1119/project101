from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from backend.main import create_app


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr("backend.bench.runner.PUBLISHED_DIR", tmp_path / "published")
    with TestClient(create_app()) as test_client:
        yield test_client


def test_health_reports_what_is_configured(client) -> None:
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model_configured"] is False and body["voice_configured"] is False


def test_endpoints_fail_loudly_without_keys(client) -> None:
    assert client.post("/run", json={"task": "ntes"}).status_code == 503
    assert client.post("/run", json={"task": "nope"}).status_code == 404
    voice = client.post("/voice", files={"audio": ("a.wav", b"RIFF0000", "audio/wav")})
    assert voice.status_code == 503 and "SARVAM_API_KEY" in voice.json()["detail"]
    reply = client.post("/voice/reply", json={"run_id": "x", "success": True})
    assert reply.status_code == 503
    assert client.get("/status/unknown").status_code == 404
    assert client.get("/stream/unknown").status_code == 404


def test_removed_unauthenticated_result_injection_endpoints(client) -> None:
    # The old API let any caller POST fabricated benchmark rows or DELETE them.
    assert client.post("/benchmark-results", json={"name": "fake"}).status_code == 404
    assert client.delete("/benchmark-results").status_code in (404, 405)


def test_bench_tasks_and_validation(client) -> None:
    body = client.get("/bench/tasks").json()
    assert len(body["tasks"]) == 8 and set(body["arms"]) == {"baseline", "optimized"}
    assert body["model_configured"] is False
    assert client.get("/bench/tasks", params={"suite": "nope"}).status_code == 404
    assert client.get("/bench/results/latest").status_code == 404
    assert client.get("/bench/runs/active").json() == {"run_id": None}
    assert client.post("/bench/runs", json={"provider": "model"}).status_code == 503
    assert client.post("/bench/runs", json={"provider": "telepathy"}).status_code == 422
    assert client.post("/bench/runs", json={"provider": "scripted", "trials": 99}).status_code == 422
    assert client.get("/bench/runs/unknown/stream").status_code == 404


@pytest.mark.usefixtures("chromium")
def test_benchmark_run_streams_over_sse_and_is_saved(client) -> None:
    started = client.post(
        "/bench/runs",
        json={"provider": "scripted", "task_ids": ["shop_orders"], "arms": ["optimized"]},
    )
    assert started.status_code == 202
    run_id = started.json()["run_id"]
    assert client.post("/bench/runs", json={"provider": "scripted"}).status_code == 409  # one at a time

    events: list[tuple[str, dict]] = []
    with client.stream("GET", f"/bench/runs/{run_id}/stream") as response:
        assert response.headers["content-type"].startswith("text/event-stream")
        kind = ""
        for line in response.iter_lines():
            if line.startswith("event: "):
                kind = line[len("event: "):]
            elif line.startswith("data: "):
                events.append((kind, json.loads(line[len("data: "):])))

    kinds = [kind for kind, _ in events]
    assert kinds == ["run_started", "trial_started", "step", "step", "trial_finished", "run_finished"]
    assert events[-1][1]["status"] == "completed"
    assert events[-2][1]["trial"]["success"] is True

    # A late subscriber gets the whole run replayed, and the result is now the latest saved run.
    with client.stream("GET", f"/bench/runs/{run_id}/stream") as response:
        replay = [line for line in response.iter_lines() if line.startswith("event: ")]
    assert len(replay) == len(events)
    latest = client.get("/bench/results/latest").json()
    assert latest["run_id"] == run_id and latest["config"]["provider"] == "scripted"
    assert "trajectory" not in latest["trials"][0]
