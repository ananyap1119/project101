"""Runtime configuration.

Everything configurable comes from environment variables (optionally loaded
from a ``.env`` file at the repository root — see ``.env.example``). Nothing in
the codebase hard-codes a key, a machine path, or a proxy workaround.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]

# Real environment variables win over .env so CI and shells can override it.
load_dotenv(ROOT / ".env", override=False)

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _env_bool(name: str, default: bool) -> bool:
    raw = _env(name)
    if not raw:
        return default
    return raw.lower() in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float | None) -> float | None:
    raw = _env(name)
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}") from exc


def _env_json(name: str) -> dict[str, Any]:
    raw = _env(name)
    if not raw:
        return {}
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{name} must be a JSON object, got {raw!r}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a JSON object, got {raw!r}")
    return value


@dataclass(frozen=True)
class Settings:
    # ── LLM endpoint (any OpenAI-compatible /chat/completions server) ────────
    llm_base_url: str
    llm_api_key: str
    llm_extra_body: dict[str, Any] = field(default_factory=dict)
    llm_timeout_seconds: float = 120.0

    # ── model ids ────────────────────────────────────────────────────────────
    baseline_model: str = "qwen/qwen3-vl-235b-a22b-instruct"
    cascade_models: tuple[str, str, str, str] = (
        "deepseek/deepseek-v3.2-exp",
        "qwen/qwen3-next-80b-a3b-thinking",
        "qwen/qwen3-vl-235b-a22b-instruct",
        "anthropic/claude-sonnet-4-5",
    )
    # Benchmark: both agents use this single model so the comparison isolates
    # the observation/action interface rather than model choice.
    bench_model: str = ""
    # How the baseline's vision model expresses click positions: "pixels" (screenshot
    # pixels) or "norm1000" (a 0–1000 grid, the convention of the Qwen-VL family).
    baseline_coords: str = "pixels"

    # ── pricing overrides (USD per million tokens) ───────────────────────────
    price_in_usd_per_mtok: float | None = None
    price_out_usd_per_mtok: float | None = None
    usd_to_inr: float = 85.0

    # ── voice (Sarvam AI) ────────────────────────────────────────────────────
    sarvam_api_key: str = ""
    sarvam_chat_model: str = "sarvam-30b"
    default_voice_language: str = "hi-IN"

    # ── runtime ──────────────────────────────────────────────────────────────
    browser_headed: bool = False
    budget_cap_inr: float = 425.0
    runtime_dir: Path = ROOT / ".runtime"
    results_dir: Path = ROOT / "results"
    cors_origin_regex: str = r"https?://(localhost|127\.0\.0\.1)(:\d+)?"

    @property
    def llm_configured(self) -> bool:
        """True when a model endpoint is usable (a key, or a keyless local server)."""
        return bool(self.llm_api_key) or self.llm_is_local

    @property
    def llm_is_local(self) -> bool:
        return any(host in self.llm_base_url for host in ("localhost", "127.0.0.1", "[::1]"))


def get_settings() -> Settings:
    """Build settings from the current environment.

    Read on every call (it is cheap) so tests can monkeypatch ``os.environ``.
    """
    base_url = _env("LLM_BASE_URL", OPENROUTER_BASE_URL).rstrip("/")
    api_key = _env("LLM_API_KEY") or _env("OPENROUTER_API_KEY")
    defaults = Settings(llm_base_url=base_url, llm_api_key=api_key)
    cascade = tuple(
        _env(f"CASCADE_TIER{i}_MODEL", defaults.cascade_models[i]) for i in range(4)
    )
    baseline_model = _env("BASELINE_MODEL", defaults.baseline_model)
    return Settings(
        llm_base_url=base_url,
        llm_api_key=api_key,
        llm_extra_body=_env_json("LLM_EXTRA_BODY"),
        llm_timeout_seconds=_env_float("LLM_TIMEOUT_SECONDS", 120.0) or 120.0,
        baseline_model=baseline_model,
        cascade_models=cascade,  # type: ignore[arg-type]
        bench_model=_env("BENCH_MODEL", baseline_model),
        baseline_coords=_env("BASELINE_COORDS", "pixels"),
        price_in_usd_per_mtok=_env_float("LLM_PRICE_IN_USD_PER_MTOK", None),
        price_out_usd_per_mtok=_env_float("LLM_PRICE_OUT_USD_PER_MTOK", None),
        usd_to_inr=_env_float("USD_TO_INR", 85.0) or 85.0,
        sarvam_api_key=_env("SARVAM_API_KEY"),
        sarvam_chat_model=_env("SARVAM_CHAT_MODEL", "sarvam-30b"),
        default_voice_language=_env("DEFAULT_VOICE_LANGUAGE", "hi-IN"),
        browser_headed=_env_bool("BROWSER_HEADED", False),
        budget_cap_inr=_env_float("BUDGET_CAP_INR", 425.0) or 425.0,
        runtime_dir=Path(_env("RUNTIME_DIR") or ROOT / ".runtime"),
        results_dir=Path(_env("RESULTS_DIR") or ROOT / "results"),
        cors_origin_regex=_env("CORS_ORIGIN_REGEX", defaults.cors_origin_regex),
    )
