"""Screenshot baseline agent.

Sees the page only as pixels and acts only through pixel coordinates — the
standard "computer-use" loop:

* every step sends a viewport screenshot to a vision model;
* actions are ``click x,y`` / ``type`` / ``press`` / ``scroll`` / ``goto``;
* the text of every earlier turn stays in the conversation, and the most recent
  ``keep_screenshots`` screenshots stay attached (older ones are dropped, which
  is what a sensible implementation does — this is a baseline, not a strawman).

It shares its loop, guardrails, task checker and accounting with the
DOM-grounded agent (:mod:`backend.agents.base`), so benchmark differences come
from the observation/action interface alone.
"""
from __future__ import annotations

import asyncio
import base64
from dataclasses import dataclass
from typing import Any

from playwright.async_api import Error as PlaywrightError

from backend.agents.base import BrowserAgent, Decision, RunContext, parse_action
from backend.browser.session import VIEWPORT
from backend.models.llm import ChatClient

# How the vision model expresses positions. Model families differ: some return
# screenshot pixels, the Qwen-VL family returns points on a 0-1000 grid. Telling
# the baseline which one it is talking to is basic competence, not an optimisation.
COORDINATE_SPACES = {
    "pixels": (
        f"The screenshot is {VIEWPORT['width']}x{VIEWPORT['height']} pixels; "
        "x,y are pixel positions in it."
    ),
    "norm1000": (
        "x,y use a 0-1000 grid over the screenshot: (0,0) is its top-left corner "
        "and (1000,1000) its bottom-right corner."
    ),
}

_PROMPT_TEMPLATE = """\
You are a web browser automation agent. Complete the user's task in the browser.

Each turn you get the current URL and a screenshot of the page. {coordinates}
Reply with ONE JSON object and nothing else.

Actions:
  {{"action":"click","x":640,"y":210,"thought":"..."}}            click the point x,y
  {{"action":"type","x":640,"y":210,"text":"...","thought":"..."}} click that field, replace its content with text
  {{"action":"press","key":"Enter","thought":"..."}}
  {{"action":"scroll","direction":"down","thought":"..."}}
  {{"action":"goto","url":"https://...","thought":"..."}}
  {{"action":"wait","thought":"..."}}
  {{"action":"done","answer":"...","thought":"..."}}

Rules:
  - As soon as the task is complete, reply with "done" and put the requested information \
in "answer", copying names, numbers, times and prices exactly as shown on the page.
  - Never sign in, check out, pay, or place an order.
"""


def system_prompt(coordinate_space: str) -> str:
    return _PROMPT_TEMPLATE.format(coordinates=COORDINATE_SPACES[coordinate_space])


@dataclass
class _Turn:
    text: str
    screenshot_b64: str
    reply: str = ""


class BaselineAgent(BrowserAgent):
    name = "baseline"

    def __init__(
        self,
        meter,
        *,
        client: ChatClient | None = None,
        model: str | None = None,
        keep_screenshots: int = 2,
        coordinate_space: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(meter, **kwargs)
        self.model = model or self.settings.baseline_model
        self.coordinate_space = coordinate_space or self.settings.baseline_coords
        if self.coordinate_space not in COORDINATE_SPACES:
            raise ValueError(f"BASELINE_COORDS must be one of {sorted(COORDINATE_SPACES)}")
        self.keep_screenshots = max(1, keep_screenshots)
        self._client = client
        self._turns: list[_Turn] = []

    @property
    def client(self) -> ChatClient:
        if self._client is None:
            self._client = ChatClient(self.settings)
        return self._client

    # ── observe ───────────────────────────────────────────────────────────────

    async def observe(self, ctx: RunContext) -> _Turn:
        png = await ctx.session.page.screenshot(full_page=False)
        turn = _Turn(
            text=(
                f"Task: {ctx.task.objective}\n"
                f"Step {ctx.step} of {ctx.max_steps}. Current URL: {ctx.session.page.url}\n"
                + (f"{ctx.feedback}\n" if ctx.feedback else "")
                + "Here is the screenshot. Reply with your next action as JSON."
            ),
            screenshot_b64=base64.standard_b64encode(png).decode(),
        )
        return turn

    def _messages(self, current: _Turn) -> list[dict]:
        turns = [*self._turns, current]
        first_with_image = len(turns) - self.keep_screenshots
        messages: list[dict] = []
        for index, turn in enumerate(turns):
            content: list[dict] = [{"type": "text", "text": turn.text}]
            if index >= first_with_image:
                content.append(
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": turn.screenshot_b64,
                        },
                    }
                )
            else:
                content[0]["text"] += "\n(screenshot omitted)"
            messages.append({"role": "user", "content": content})
            if turn.reply:
                messages.append({"role": "assistant", "content": turn.reply})
        return messages

    # ── decide ────────────────────────────────────────────────────────────────

    async def decide(self, ctx: RunContext, observation: _Turn) -> Decision:
        if self.scripted is not None:
            action = await self.scripted.next_action(
                agent=self.name, page=ctx.session.page, snapshot=None, step=ctx.step
            )
            return Decision(action=action, model="scripted")
        resp = await self.client.chat(
            system=system_prompt(self.coordinate_space),
            messages=self._messages(observation),
            model=self.model,
            max_tokens=512,
        )
        observation.reply = resp.text
        self._turns.append(observation)
        return Decision(
            action=parse_action(resp.text), model=self.model, response=resp, raw=resp.text
        )

    # ── act ───────────────────────────────────────────────────────────────────

    def _coords(self, action: dict) -> tuple[int, int] | None:
        """The action's target in viewport pixels; tolerates ``"x": [x, y]``."""
        x, y = action.get("x"), action.get("y")
        if isinstance(x, (list, tuple)) and len(x) >= 2:
            x, y = x[0], x[1]
        try:
            px, py = float(x), float(y)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return None
        if self.coordinate_space == "norm1000" and self.scripted is None:
            px, py = px * VIEWPORT["width"] / 1000, py * VIEWPORT["height"] / 1000
        return round(px), round(py)

    async def _element_at(self, ctx: RunContext, action: dict) -> dict:
        coords = self._coords(action)
        if coords is None:
            return {}
        try:
            return await ctx.session.page.evaluate(
                """([x, y]) => {
                    const el = document.elementFromPoint(x, y);
                    if (!el) return {};
                    // Only a real control has a label; a click on page background has none.
                    const control = el.closest('button, a, input, textarea, select, [role="button"], [role="link"]');
                    if (!control) return {};
                    return {
                        label: (control.innerText || control.value || control.getAttribute('aria-label') || '').trim(),
                        type: control.getAttribute('type') || '',
                    };
                }""",
                list(coords),
            )
        except PlaywrightError:
            return {}

    async def click_label(self, ctx: RunContext, action: dict, observation: Any) -> str:
        return str((await self._element_at(ctx, action)).get("label", ""))

    async def typing_target_type(self, ctx: RunContext, action: dict, observation: Any) -> str:
        return str((await self._element_at(ctx, action)).get("type", ""))

    async def act(self, ctx: RunContext, action: dict, observation: Any) -> bool:
        page = ctx.session.page
        kind = action.get("action", "wait")
        try:
            if kind == "click":
                coords = self._coords(action)
                if coords is None:
                    return False
                await page.mouse.click(*coords)
            elif kind == "type":
                coords = self._coords(action)
                if coords is not None:
                    await page.mouse.click(*coords)
                focused_is_field = await page.evaluate(
                    """() => {
                        const el = document.activeElement;
                        return !!el && (['INPUT', 'TEXTAREA'].includes(el.tagName) || el.isContentEditable);
                    }"""
                )
                if not focused_is_field:
                    return False
                await page.keyboard.press("Control+A")
                await page.keyboard.type(str(action.get("text", "")), delay=15)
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
        except PlaywrightError:
            return False
        await asyncio.sleep(0.4)  # let client-side rendering catch up
        return True
