"""DOM-grounded agent.

Sees the page as text and acts on elements by number:

* **DOM grounding** — each step sends a numbered list of the visible interactive
  elements plus the page's visible text (:mod:`backend.agents.dom_extractor`);
  no screenshot is sent on the default tier. Actions name an element number, so
  there is no pixel-coordinate guessing.
* **Trajectory summarisation** (optional) — older turns are compressed by a
  cheap model every few steps (:mod:`backend.agents.summarizer`).
* **Model cascade** (optional) — a cheap text model handles the common case and
  the router escalates to stronger / vision models only after failed or
  unparseable actions (:mod:`backend.models.router`). Vision tiers additionally
  get a screenshot.

Loop, guardrails, task checker and accounting are shared with the screenshot
baseline (:mod:`backend.agents.base`).
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
from dataclasses import dataclass, replace
from typing import Any

from playwright.async_api import Error as PlaywrightError

from backend.agents import site_helpers
from backend.agents.base import BrowserAgent, Decision, RunContext, is_uncertain, parse_action
from backend.agents.dom_extractor import DomSnapshot, dom_to_prompt, extract_dom
from backend.agents.summarizer import maybe_summarise
from backend.models.llm import ModelResponse
from backend.models.router import ModelRouter

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
You are a web browser automation agent. Complete the user's task in the browser.

Each turn you get the current URL, a numbered list of the interactive elements \
on the page, and the page's visible text. Reply with ONE JSON object and nothing else.

Actions:
  {"action":"click","n":3,"thought":"..."}                 n = element number from the list
  {"action":"type","n":2,"text":"...","thought":"..."}      replace the content of field n with text
  {"action":"press","key":"Enter","thought":"..."}
  {"action":"scroll","direction":"down","thought":"..."}
  {"action":"goto","url":"https://...","thought":"..."}
  {"action":"wait","thought":"..."}
  {"action":"done","answer":"...","thought":"..."}

Rules:
  - As soon as the task is complete, reply with "done" and put the requested information \
in "answer", copying names, numbers, times and prices exactly as shown on the page.
  - Never sign in, check out, pay, or place an order.
"""

_AGGREGATE_PAGES = 12


@dataclass
class Flags:
    summarization: bool = True
    cascade: bool = True

    @classmethod
    def from_layers(cls, layers: list[int]) -> Flags:
        """Map the API's layer numbers (2 = summarisation, 3 = cascade) to flags."""
        return cls(summarization=2 in layers, cascade=3 in layers)


def _merge(primary: ModelResponse, extra: ModelResponse | None) -> ModelResponse:
    """Fold an auxiliary call (summarisation) into the step's main model call."""
    if extra is None:
        return primary
    unpriced = primary.cost_usd is None or extra.cost_usd is None
    return replace(
        primary,
        input_tokens=primary.input_tokens + extra.input_tokens,
        output_tokens=primary.output_tokens + extra.output_tokens,
        latency_ms=primary.latency_ms + extra.latency_ms,
        cost_usd=None if unpriced else primary.cost_usd + extra.cost_usd,  # type: ignore[operator]
        cost_inr=primary.cost_inr + extra.cost_inr,
    )


class OptimizedAgent(BrowserAgent):
    name = "optimized"

    def __init__(
        self,
        meter,
        *,
        flags: Flags | None = None,
        router: Any | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(meter, **kwargs)
        self.flags = flags or Flags()
        self._router = router
        self._conversation: list[dict] = []
        self._collected_text: list[str] = []
        self._route_log: list[dict] = []

    @property
    def router(self) -> Any:
        if self._router is None:
            self._router = ModelRouter(settings=self.settings)
        return self._router

    # ── live-site setup and page text ─────────────────────────────────────────

    async def on_start(self, ctx: RunContext) -> None:
        preflight = await site_helpers.run_preflight(ctx.session.page, ctx.task)
        self._collected_text.extend(preflight.page_text)
        self._route_log.extend(preflight.route_log)

    async def page_text(self, ctx: RunContext) -> str:
        body = await ctx.session.body_text()
        extra = await site_helpers.extra_page_text(ctx.session.page, ctx.task)
        if extra:
            body += f"\n{extra}"
        if not getattr(ctx.task, "aggregate_page_text", False):
            return "\n\n".join([*self._collected_text, body]) if self._collected_text else body
        self._collected_text.append(f"PAGE {ctx.session.page.url}\n{body}")
        self._collected_text = self._collected_text[-_AGGREGATE_PAGES:]
        return "\n\n".join(self._collected_text)

    # ── observe ───────────────────────────────────────────────────────────────

    async def observe(self, ctx: RunContext) -> DomSnapshot:
        return await extract_dom(ctx.session.page)

    # ── decide ────────────────────────────────────────────────────────────────

    async def decide(self, ctx: RunContext, observation: DomSnapshot) -> Decision:
        if self.scripted is not None:
            action = await self.scripted.next_action(
                agent=self.name, page=ctx.session.page, snapshot=observation, step=ctx.step
            )
            return Decision(action=action, model="scripted")

        summary_resp: ModelResponse | None = None
        if self.flags.summarization:
            self._conversation, summary_resp = await maybe_summarise(
                self._conversation, ctx.step, self.router
            )

        route = self.router.decide(
            cascade=self.flags.cascade,
            consecutive_failures=ctx.consecutive_failures,
            consecutive_uncertain=ctx.consecutive_uncertain,
            dom_element_count=len(observation.elements),
        )
        user_text = (
            f"Task: {ctx.task.objective}\n"
            f"Step {ctx.step} of {ctx.max_steps}.\n"
            + (f"{ctx.feedback}\n" if ctx.feedback else "")
            + f"\n{dom_to_prompt(observation)}"
        )
        message: dict = {"role": "user", "content": user_text}
        if route.needs_vision:
            png = await ctx.session.page.screenshot(full_page=False)
            message = {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_text},
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": base64.standard_b64encode(png).decode(),
                        },
                    },
                ],
            }
        resp = await self.router.call(
            decision=route, system=SYSTEM_PROMPT, messages=[*self._conversation, message]
        )
        action = parse_action(resp.text)
        # History stays text-only so it is cheap to resend and to summarise.
        self._conversation.append({"role": "user", "content": user_text})
        # Keep an unparseable reply verbatim so the model can see what it got wrong.
        said = resp.text[:300] if is_uncertain(action) else json.dumps(action, ensure_ascii=False)
        self._conversation.append({"role": "assistant", "content": said})
        self._route_log.append(
            {
                "step": ctx.step,
                "tier": route.tier,
                "model": route.model,
                "reason": route.reason,
                "action": action.get("action"),
            }
        )
        return Decision(
            action=action, model=route.model, response=_merge(resp, summary_resp), raw=resp.text
        )

    # ── guardrail lookups ─────────────────────────────────────────────────────

    async def click_label(self, ctx: RunContext, action: dict, observation: DomSnapshot) -> str:
        element = observation.element(action.get("n"))
        return element.label if element else ""

    async def typing_target_type(
        self, ctx: RunContext, action: dict, observation: DomSnapshot
    ) -> str:
        element = observation.element(action.get("n"))
        return element.input_type if element else ""

    async def adjust(self, ctx: RunContext, action: dict, observation: DomSnapshot) -> dict:
        return await site_helpers.adjust_action(ctx.session.page, ctx.task, action, observation)

    # ── act ───────────────────────────────────────────────────────────────────

    async def act(self, ctx: RunContext, action: dict, observation: DomSnapshot) -> bool:
        page = ctx.session.page
        kind = action.get("action", "wait")
        element = observation.element(action.get("n"))
        try:
            if kind == "click":
                if element is None:
                    return False
                try:
                    await page.locator(element.selector).first.click(timeout=4_000)
                except PlaywrightError:
                    await page.mouse.click(element.x, element.y)  # covered or detached
            elif kind == "type":
                text = str(action.get("text", ""))
                if element is None:
                    return False
                field = page.locator(element.selector).first
                await field.fill(text, timeout=4_000)
                if (await field.input_value(timeout=2_000)) != text:
                    return False
                await site_helpers.after_action(page, ctx.task, action, observation)
            elif kind == "press":
                await page.keyboard.press(str(action.get("key", "Enter")))
            elif kind == "scroll":
                direction = action.get("direction", "down")
                dx = {"right": 400, "left": -400}.get(direction, 0)
                dy = {"down": 400, "up": -400}.get(direction, 0)
                await page.mouse.wheel(dx, dy)
            elif kind == "goto":
                await ctx.session.goto(str(action.get("url", "")))
            elif kind == "wait":
                await asyncio.sleep(1.0)
            else:
                return False
        except PlaywrightError as exc:
            log.debug("action %s failed: %s", kind, str(exc).splitlines()[0])
            return False
        await asyncio.sleep(0.4)  # let client-side rendering catch up
        return True

    def completion_detail(self, ctx: RunContext | None) -> dict[str, Any]:
        stats = getattr(self._router, "stats", None)
        return {
            "cascade": stats.ratio_str() if stats else "n/a",
            "route_log": self._route_log,
            "flags": {"summarization": self.flags.summarization, "cascade": self.flags.cascade},
        }
