from __future__ import annotations

import asyncio

import pytest

_KEYS = (
    "OPENROUTER_API_KEY", "LLM_API_KEY", "LLM_BASE_URL", "LLM_EXTRA_BODY", "SARVAM_API_KEY",
    "BENCH_MODEL", "BASELINE_MODEL", "LLM_PRICE_IN_USD_PER_MTOK", "LLM_PRICE_OUT_USD_PER_MTOK",
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """Tests never see the developer's real keys and never write into the repo."""
    for key in _KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("RESULTS_DIR", str(tmp_path / "results"))
    monkeypatch.setenv("RUNTIME_DIR", str(tmp_path / "runtime"))


@pytest.fixture(scope="session")
def chromium() -> None:
    """Skip browser tests when Playwright's Chromium is not installed."""
    from backend.browser.session import BrowserUnavailableError, open_browser

    async def probe() -> None:
        async with open_browser():
            pass

    try:
        asyncio.run(probe())
    except BrowserUnavailableError as exc:
        pytest.skip(f"Chromium unavailable: {exc}")
