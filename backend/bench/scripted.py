"""Scripted policy: replays a task's reference solution through an agent.

This is **not a model** and its results are not benchmark numbers. It exists so
the harness can be tested end to end with no API key: the reference solution in
``tasks.json`` is written as CSS selectors, and this policy translates each step
into the action space of whichever agent is running —

* for the DOM-grounded agent: the element's number in the current DOM snapshot;
* for the screenshot baseline: the pixel centre of the element.

If both agents can complete every task this way, the fixtures are solvable
through both interfaces and the executors, guardrails and checker all work.
"""
from __future__ import annotations

from typing import Any

from backend.agents.dom_extractor import AGENT_ID_ATTR
from backend.bench.tasks import BenchTask


class ScriptError(RuntimeError):
    """The reference solution could not be mapped onto the current page."""


class ReplayPolicy:
    def __init__(self, task: BenchTask) -> None:
        self.task = task
        self._steps = list(task.script)

    async def next_action(self, *, agent: str, page: Any, snapshot: Any, step: int) -> dict:
        if step > len(self._steps):
            return {"action": "done", "answer": "", "thought": "script exhausted"}
        spec = self._steps[step - 1]
        if "done" in spec:
            return {"action": "done", "answer": spec["done"], "thought": "scripted"}
        if "press" in spec:
            return {"action": "press", "key": spec["press"], "thought": "scripted"}

        kind = "click" if "click" in spec else "type"
        selector = spec[kind]
        action: dict[str, Any] = {"action": kind, "thought": f"scripted {selector}"}
        if kind == "type":
            action["text"] = spec["text"]
        locator = page.locator(selector).first
        if await locator.count() == 0:
            raise ScriptError(f"{self.task.id} step {step}: {selector!r} not on page")

        if snapshot is not None:  # DOM-grounded agent: address by element number
            number = await locator.get_attribute(AGENT_ID_ATTR)
            if number is None:
                raise ScriptError(
                    f"{self.task.id} step {step}: {selector!r} missing from the DOM snapshot"
                )
            action["n"] = int(number)
        else:  # screenshot baseline: address by pixel position
            await locator.scroll_into_view_if_needed()
            box = await locator.bounding_box()
            if box is None:
                raise ScriptError(f"{self.task.id} step {step}: {selector!r} is not visible")
            action["x"] = round(box["x"] + box["width"] / 2)
            action["y"] = round(box["y"] + box["height"] / 2)
        return action
