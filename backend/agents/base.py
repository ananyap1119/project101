"""Pieces shared by the screenshot baseline and the DOM-grounded agent.

Both agents speak the same action vocabulary, are judged by the same task
checker, obey the same guardrails and report the same :class:`AgentResult`, so
the only thing that differs between them is *how they see and address the page*.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Protocol

from playwright.async_api import Error as PlaywrightError
from pydantic import BaseModel, Field

from backend.agents import guardrails
from backend.browser.session import BrowserSession, BrowserUnavailableError, open_browser
from backend.config import Settings, get_settings
from backend.instrumentation.meter import BudgetExceededError, MeterEvent, RunMeter
from backend.models.llm import ModelError, ModelResponse

log = logging.getLogger(__name__)

VALID_ACTIONS = frozenset({"click", "type", "press", "scroll", "goto", "wait", "done"})
DEFAULT_MAX_STEPS = 15

StepCallback = Callable[[dict[str, Any]], Awaitable[None]]


class ScriptedPolicy(Protocol):
    """A deterministic stand-in for the model (harness self-tests, no API calls)."""

    async def next_action(self, *, agent: str, page: Any, snapshot: Any, step: int) -> dict: ...


class AgentResult(BaseModel):
    agent: str
    success: bool
    elapsed_seconds: float
    final_step: str
    steps: int = 0
    model_calls: int = 0
    model_latency_ms: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cost_usd: float | None = None
    total_cost_inr: float = 0.0
    answer: str = ""
    extracted_answer: str = ""
    failure_reason: str = ""
    trajectory: list[dict[str, Any]] = Field(default_factory=list)


@dataclass
class Usage:
    """Running totals for one agent run. Cost stays ``None`` until a call is priced."""

    input_tokens: int = 0
    output_tokens: int = 0
    model_calls: int = 0
    model_latency_ms: int = 0
    cost_usd: float | None = None
    cost_inr: float = 0.0
    unpriced_calls: int = 0

    def add(self, resp: ModelResponse) -> None:
        self.model_calls += 1
        self.input_tokens += resp.input_tokens
        self.output_tokens += resp.output_tokens
        self.model_latency_ms += resp.latency_ms
        self.cost_inr += resp.cost_inr
        if resp.cost_usd is None:
            self.unpriced_calls += 1
        else:
            self.cost_usd = (self.cost_usd or 0.0) + resp.cost_usd

    @property
    def total_cost_usd(self) -> float | None:
        """Total cost, or ``None`` if any call could not be priced."""
        if self.unpriced_calls or self.cost_usd is None:
            return None
        return round(self.cost_usd, 8)


# ── action parsing ────────────────────────────────────────────────────────────

_PARSE_ERROR = {"action": "wait", "thought": "parse_error", "confidence": 0.0}


def parse_action(text: str) -> dict:
    """Extract one action object from a model reply.

    Tolerates ``<think>`` blocks, markdown fences and prose around the JSON.
    Returns a ``wait`` action tagged ``parse_error`` when nothing usable is found.
    """
    text = (text or "").strip()
    stripped = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    if not stripped:  # reply was cut off inside an unclosed <think> block
        stripped = re.sub(r"<think>.*$", "", text, flags=re.DOTALL).strip()
    text = stripped or text
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
        text = re.sub(r"\n?```\s*$", "", text).strip()

    candidates = [text]
    # Outermost {...} span, then every flat {...} from last to first.
    first, last = text.find("{"), text.rfind("}")
    if 0 <= first < last:
        candidates.append(text[first : last + 1])
    candidates.extend(m.group() for m in reversed(list(re.finditer(r"\{[^{}]+\}", text))))
    for candidate in candidates:
        try:
            obj = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("action"), str):
            return normalise_action(obj)
    return _salvage(text) or dict(_PARSE_ERROR)


_ACTION_ALIASES = {
    "tap": "click", "press_button": "click", "select": "click",
    "input": "type", "fill": "type", "enter_text": "type", "write": "type",
    "key": "press", "keypress": "press", "press_key": "press",
    "navigate": "goto", "open": "goto",
    "finish": "done", "answer": "done", "complete": "done", "stop": "done",
}
_KEY_NAMES = {
    "enter": "Enter", "return": "Enter", "tab": "Tab", "esc": "Escape", "escape": "Escape",
    "backspace": "Backspace", "delete": "Delete", "space": "Space",
    "down": "ArrowDown", "arrowdown": "ArrowDown", "up": "ArrowUp", "arrowup": "ArrowUp",
    "left": "ArrowLeft", "arrowleft": "ArrowLeft", "right": "ArrowRight", "arrowright": "ArrowRight",
}


def normalise_action(action: dict) -> dict:
    """Put a parsed action into canonical form.

    Models vary the surface of an action without changing its meaning — a
    synonym for the verb, ``"key": ["Enter"]`` or ``"enter"``, the answer under
    ``"result"``. Both agents get the same normalisation, so neither loses a
    step to spelling.
    """
    kind = str(action.get("action", "")).strip().lower().replace(" ", "_")
    action["action"] = _ACTION_ALIASES.get(kind, kind)
    for field in ("key", "text", "direction", "url"):
        value = action.get(field)
        if isinstance(value, (list, tuple)):
            action[field] = value[0] if value else ""
    if "key" in action:
        key = str(action["key"]).strip()
        action["key"] = _KEY_NAMES.get(key.lower(), key)
    if action["action"] == "done" and not action.get("answer"):
        for alias in ("extracted_answer", "result", "final_answer", "response"):
            if action.get(alias):
                action["answer"] = action[alias]
                break
    return action


_SALVAGE_NUMBER = re.compile(r'"(x|y|n)"\s*:\s*"?(-?\d+(?:\.\d+)?)')
_SALVAGE_STRING = re.compile(r'"(action|text|key|direction|url|answer)"\s*:\s*"((?:[^"\\]|\\.)*)"')


def _salvage(text: str) -> dict | None:
    """Recover an action from almost-JSON (a stray quote, a missing brace).

    Small models slip on JSON syntax far more often than on intent. Reading the
    fields they clearly wrote is fairer to both agents than discarding the step.
    """
    fields: dict[str, Any] = {}
    for key, value in _SALVAGE_STRING.findall(text):
        fields.setdefault(key, value.replace('\\"', '"'))
    for key, value in _SALVAGE_NUMBER.findall(text):
        fields.setdefault(key, float(value) if "." in value else int(value))
    if "action" not in fields:
        return None
    fields = normalise_action(fields)
    if fields["action"] not in VALID_ACTIONS:
        return None
    fields["thought"] = "salvaged from malformed JSON"
    return fields


def is_uncertain(action: dict) -> bool:
    return action.get("thought") == "parse_error" or action.get("action") not in VALID_ACTIONS


def action_signature(action: dict) -> str:
    """Stable identity of an action, used to detect an agent stuck in a loop."""
    keys = ("action", "n", "x", "y", "text", "key", "direction", "url")
    return "|".join(f"{k}={action[k]}" for k in keys if k in action)


def describe_outcome(action: dict, ok: bool) -> str:
    """One line telling the model what became of its previous action."""
    if action.get("thought") == "parse_error":
        return (
            "Your previous reply could not be read as a JSON action, so nothing happened. "
            "Reply with exactly one JSON object."
        )
    shown = json.dumps({k: v for k, v in action.items() if k not in ("thought", "confidence")},
                       ensure_ascii=False)
    if ok:
        return f"Your previous action {shown} was executed."
    return (
        f"Your previous action {shown} FAILED: the target does not exist or cannot take that "
        "action. Choose a different target."
    )


# ── task protocol ─────────────────────────────────────────────────────────────


def early_exit(task: Any, page_text: str) -> bool:
    """Live read-only tasks finish as soon as the answer is on the page.

    Benchmark tasks set ``early_exit = False``: the agent must decide for itself
    that it is done and report the answer.
    """
    return bool(getattr(task, "early_exit", True)) and bool(task.success(page_text))


async def judge(task: Any, session: BrowserSession, page_text: str, answer: str) -> bool:
    """Final verdict for a run: the task's own checker decides, never the agent."""
    verify = getattr(task, "verify", None)
    if verify is not None:
        return bool(await verify(page=session.page, page_text=page_text, answer=answer))
    return bool(task.success(page_text))


def task_max_steps(task: Any, override: int | None = None) -> int:
    return int(override or getattr(task, "max_steps", None) or DEFAULT_MAX_STEPS)


# ── the agent loop ────────────────────────────────────────────────────────────


_MAX_IDENTICAL_ACTIONS = 4
_HEADED_CLOSE_DELAY_S = 4.0
# Final states that mean the run broke, as opposed to the agent finishing (rightly or wrongly).
_ERROR_STEPS = frozenset(
    {"browser_unavailable", "browser_error", "model_error", "budget_exceeded", "internal_error"}
)


@dataclass
class Decision:
    """One step's chosen action plus the model call (if any) that produced it."""

    action: dict
    model: str
    response: ModelResponse | None = None
    raw: str = ""  # the model's reply text, kept (truncated) in the trajectory for audit


@dataclass
class RunContext:
    task: Any
    session: BrowserSession
    usage: Usage
    max_steps: int
    step: int = 0
    consecutive_failures: int = 0
    consecutive_uncertain: int = 0
    # What happened to the previous action; both agents show this to the model.
    feedback: str = ""


class BrowserAgent:
    """Observe → decide → guard → act, until ``done`` or the step budget runs out.

    Subclasses implement :meth:`observe`, :meth:`decide` and :meth:`act`.
    """

    name = "agent"

    def __init__(
        self,
        meter: RunMeter,
        *,
        settings: Settings | None = None,
        scripted: ScriptedPolicy | None = None,
        on_step: StepCallback | None = None,
        max_steps: int | None = None,
    ) -> None:
        self.meter = meter
        self.settings = settings or get_settings()
        self.scripted = scripted
        self.on_step = on_step
        self._max_steps_override = max_steps

    # ── hooks for subclasses ──────────────────────────────────────────────────

    async def on_start(self, ctx: RunContext) -> None:
        """Called once after the start URL has loaded."""

    async def page_text(self, ctx: RunContext) -> str:
        return await ctx.session.body_text()

    async def observe(self, ctx: RunContext) -> Any:
        raise NotImplementedError

    async def decide(self, ctx: RunContext, observation: Any) -> Decision:
        raise NotImplementedError

    async def click_label(self, ctx: RunContext, action: dict, observation: Any) -> str:
        """Visible label of what a click action would hit (for guardrails)."""
        raise NotImplementedError

    async def typing_target_type(self, ctx: RunContext, action: dict, observation: Any) -> str:
        """The ``type`` attribute of the field a type action would fill."""
        return ""

    async def adjust(self, ctx: RunContext, action: dict, observation: Any) -> dict:
        return action

    async def act(self, ctx: RunContext, action: dict, observation: Any) -> bool:
        """Execute ``action``; return False if the browser rejected it."""
        raise NotImplementedError

    def completion_detail(self, ctx: RunContext | None) -> dict[str, Any]:
        return {}

    # ── the loop ──────────────────────────────────────────────────────────────

    async def run(self, task: Any) -> AgentResult:
        usage = Usage()
        trajectory: list[dict[str, Any]] = []
        success = False
        final_step = "not_started"
        failure_reason = ""
        answer = ""
        final_text = ""
        elapsed = 0.0
        ctx: RunContext | None = None
        headed = bool(getattr(task, "headed", False)) or self.settings.browser_headed

        try:
            async with open_browser(
                headed=headed, profile_dir=getattr(task, "browser_profile_dir", None)
            ) as session:
                ctx = RunContext(
                    task=task,
                    session=session,
                    usage=usage,
                    max_steps=task_max_steps(task, self._max_steps_override),
                )
                started = time.perf_counter()
                try:
                    final_step, answer, final_text = await self._loop(ctx, trajectory)
                    success = await judge(task, session, final_text, answer)
                    if not success:
                        failure_reason = (
                            "answer_rejected_by_checker" if final_step.startswith("done") else final_step
                        )
                except guardrails.GuardrailViolation as exc:
                    final_step, failure_reason = "guardrail_blocked", str(exc)
                except BudgetExceededError as exc:
                    final_step, failure_reason = "budget_exceeded", str(exc)
                except ModelError as exc:
                    final_step, failure_reason = "model_error", str(exc)
                except PlaywrightError as exc:
                    final_step, failure_reason = "browser_error", str(exc).splitlines()[0]
                elapsed = time.perf_counter() - started
                if headed:
                    await asyncio.sleep(_HEADED_CLOSE_DELAY_S)  # let a human see the result
        except BrowserUnavailableError as exc:
            final_step, failure_reason = "browser_unavailable", str(exc)
        except Exception as exc:  # defensive boundary: a run must always return a result
            log.exception("%s: unexpected failure", self.name)
            final_step, failure_reason = "internal_error", f"{type(exc).__name__}: {exc}"

        if failure_reason:
            log.info("%s failed: %s (%s)", self.name, final_step, failure_reason)
        extract = getattr(task, "extract_answer", None)
        extracted = (extract(final_text) if extract and final_text else "") or answer
        structured = getattr(task, "structured_result", None)
        result = AgentResult(
            agent=self.name,
            success=success,
            elapsed_seconds=round(elapsed, 2),
            final_step=final_step,
            steps=len(trajectory),
            model_calls=usage.model_calls,
            model_latency_ms=usage.model_latency_ms,
            total_input_tokens=usage.input_tokens,
            total_output_tokens=usage.output_tokens,
            total_cost_usd=usage.total_cost_usd,
            total_cost_inr=round(usage.cost_inr, 4),
            answer=answer,
            extracted_answer=extracted,
            failure_reason=failure_reason,
            trajectory=trajectory,
        )
        await self.meter.publish(
            MeterEvent(
                run_id=self.meter.run_id,
                agent=self.name,
                event="error" if final_step in _ERROR_STEPS else "agent_complete",
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                cumulative_cost_inr=round(usage.cost_inr, 4),
                elapsed_seconds=round(elapsed, 2),
                current_step=final_step,
                detail=json.dumps(
                    {
                        "success": success,
                        "failure_reason": failure_reason,
                        "extracted_answer": extracted,
                        "structured_result": structured(final_text)
                        if structured and final_text
                        else None,
                        "task_type": getattr(task, "name", "unknown"),
                        **self.completion_detail(ctx),
                    },
                    ensure_ascii=False,
                ),
            )
        )
        return result

    async def _loop(self, ctx: RunContext, trajectory: list[dict[str, Any]]) -> tuple[str, str, str]:
        """Run steps; returns (final_step, answer, final_page_text)."""
        task, session = ctx.task, ctx.session
        await session.goto(task.start_url)
        await self.on_start(ctx)
        last_signature, repeats = "", 0

        for step in range(1, ctx.max_steps + 1):
            ctx.step = step
            text = await self.page_text(ctx)
            if early_exit(task, text):
                return f"answer_visible_before_step_{step}", "", text

            observation = await self.observe(ctx)
            decision = await self.decide(ctx, observation)
            action = decision.action
            resp = decision.response
            if resp is not None:
                ctx.usage.add(resp)
            ctx.consecutive_uncertain = ctx.consecutive_uncertain + 1 if is_uncertain(action) else 0

            record = {
                "agent": self.name,
                "step": step,
                "url": session.page.url,
                "action": {k: v for k, v in action.items() if k != "thought"},
                "thought": str(action.get("thought", ""))[:200],
                "model": decision.model,
                "input_tokens": resp.input_tokens if resp else 0,
                "output_tokens": resp.output_tokens if resp else 0,
                "latency_ms": resp.latency_ms if resp else 0,
                "cost_usd": resp.cost_usd if resp else None,
                "reply": decision.raw[:400],
                "ok": True,
            }
            trajectory.append(record)
            try:
                await self.meter.publish_model_usage(
                    agent=self.name,
                    current_step=f"step_{step}:{action.get('action', '?')}",
                    model=decision.model,
                    input_tokens=record["input_tokens"],
                    output_tokens=record["output_tokens"],
                    latency_ms=record["latency_ms"],
                    cost_inr=resp.cost_inr if resp else 0.0,
                )
                action = await self.adjust(ctx, action, observation)
                kind = action.get("action")

                if kind == "done":
                    await asyncio.sleep(0.3)
                    answer = action.get("answer") or action.get("extracted_answer") or ""
                    if not isinstance(answer, str):  # some models return a JSON object
                        answer = json.dumps(answer, ensure_ascii=False)
                    return f"done_step_{step}", answer, await self.page_text(ctx)

                # Guardrails run before anything touches the page.
                if kind == "click":
                    guardrails.check_label(await self.click_label(ctx, action, observation), task)
                elif kind == "type":
                    guardrails.check_typing(await self.typing_target_type(ctx, action, observation))
                elif kind == "goto":
                    guardrails.check_url(str(action.get("url", "")), task)

                record["ok"] = await self.act(ctx, action, observation)
                await session.settle()
                guardrails.check_url(session.page.url, task)
            except Exception:
                record["ok"] = False
                raise
            finally:
                if self.on_step is not None:
                    await self.on_step(record)

            ctx.consecutive_failures = 0 if record["ok"] else ctx.consecutive_failures + 1
            ctx.feedback = describe_outcome(action, record["ok"])
            signature = action_signature(action)
            repeats = repeats + 1 if signature == last_signature else 1
            last_signature = signature
            if repeats >= _MAX_IDENTICAL_ACTIONS:
                return "stuck_repeating_action", "", await self.page_text(ctx)

        return "max_steps_reached", "", await self.page_text(ctx)
