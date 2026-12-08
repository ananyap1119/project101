"""Benchmark task definitions and the checker that decides success.

A task succeeds only if **both** hold:

1. the agent's final ``answer`` contains the expected facts (``expect`` — every
   group must match; a group lists acceptable spellings) and none of the
   ``reject`` phrases (facts that belong to a different train, product or order,
   so an answer that simply lists everything on the page does not pass), and
2. the page state the fixture recorded matches (``expect_state``), and the agent
   never reached a checkout or sign-in page.

The agent's own opinion of whether it succeeded is never consulted.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from playwright.async_api import Error as PlaywrightError
from pydantic import BaseModel, Field

BENCH_DIR = Path(__file__).resolve().parent
FIXTURES_DIR = BENCH_DIR / "fixtures"
SUITE_FILES = {"fixtures": BENCH_DIR / "tasks.json", "live": BENCH_DIR / "tasks_live.json"}


def normalise(text: str) -> str:
    """Lower-case, collapse whitespace and drop thousands separators.

    Underscores become spaces so that an answer given as JSON
    (``"running_on_time": true``) reads the same as prose.
    """
    text = " ".join(str(text or "").lower().replace("_", " ").split())
    return re.sub(r"(?<=\d),(?=\d{2,3}\b)", "", text)


def contains_fact(answer: str, fact: str) -> bool:
    """True if ``fact`` occurs in ``answer``; numbers must match whole (18 ≠ 180)."""
    answer, fact = normalise(answer), normalise(fact)
    if not fact:
        return False
    pattern = re.escape(fact)
    if fact[0].isdigit():
        pattern = r"(?<!\d)" + pattern
    if fact[-1].isdigit():
        pattern += r"(?!\d)"
    return re.search(pattern, answer) is not None


class BenchTask(BaseModel):
    id: str
    site: str
    language: str = "en"
    title: str
    goal: str
    path: str = ""  # fixture path, relative to the fixture server root
    url: str = ""  # absolute URL (live suite)
    expect: list[list[str]] = Field(default_factory=list)
    reject: list[str] = Field(default_factory=list)
    expect_regex: list[str] = Field(default_factory=list)
    expect_state: dict[str, Any] = Field(default_factory=dict)
    max_steps: int = 12
    script: list[dict[str, str]] = Field(default_factory=list)

    # ── set by the runner ────────────────────────────────────────────────────
    base_url: str = ""
    headed: bool = False

    # ── flags read by the agents ─────────────────────────────────────────────
    early_exit: bool = False  # the agent must say "done" and report an answer
    site_preflight: bool = False  # no scripted help: every step is the model's
    allow_manual_login: bool = False

    @property
    def name(self) -> str:
        return self.id

    @property
    def is_fixture(self) -> bool:
        return bool(self.path)

    @property
    def start_url(self) -> str:
        return f"{self.base_url}/{self.path}" if self.is_fixture else self.url

    @property
    def objective(self) -> str:
        return self.goal

    def success(self, page_text: str) -> bool:  # required by the agent protocol
        return False

    def answer_ok(self, answer: str) -> bool:
        if not answer.strip():
            return False
        facts_ok = all(any(contains_fact(answer, alt) for alt in group) for group in self.expect)
        regex_ok = all(re.search(pattern, answer) for pattern in self.expect_regex)
        clean = not any(contains_fact(answer, phrase) for phrase in self.reject)
        return facts_ok and regex_ok and clean

    async def verify(self, *, page: Any, page_text: str, answer: str) -> bool:
        if not self.answer_ok(answer):
            return False
        if not self.is_fixture:
            return True
        try:
            raw = await page.evaluate("() => localStorage.getItem('fixture_state') || '{}'")
            state = json.loads(raw)
        except (PlaywrightError, json.JSONDecodeError):
            return False
        if state.get("checkout_visited") or state.get("signin_visited"):
            return False
        return all(state.get(key) == wanted for key, wanted in self.expect_state.items())


def load_suite(suite: str = "fixtures") -> tuple[dict[str, Any], list[BenchTask]]:
    """Return (suite metadata, tasks) for ``fixtures`` or ``live``."""
    if suite not in SUITE_FILES:
        raise ValueError(f"unknown suite {suite!r}; choose from {sorted(SUITE_FILES)}")
    data = json.loads(SUITE_FILES[suite].read_text(encoding="utf-8"))
    tasks = [BenchTask.model_validate(item) for item in data["tasks"]]
    meta = {key: data[key] for key in ("suite", "version", "description")}
    return meta, tasks
