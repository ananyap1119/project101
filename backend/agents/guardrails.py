"""Safety guardrails shared by both agents.

The agents browse real shopping and railway sites, so two classes of action are
refused in code rather than left to the prompt:

* **purchase** — checkout, payment and order-placement controls and pages;
* **authentication** — sign-in pages and password fields. A task may set
  ``allow_manual_login = True``; the *user* then signs in by hand in the visible
  browser window, and the agent still never types into a password field.

A refusal ends the run with ``guardrail_blocked`` — it is never retried.
"""
from __future__ import annotations

import re
from typing import Any

_PURCHASE_LABELS = (
    "place order",
    "place your order",
    "proceed to buy",
    "proceed to checkout",
    "proceed to pay",
    "checkout",
    "buy now",
    "pay now",
    "confirm order",
    "complete purchase",
    "use this payment method",
)
_AUTH_LABELS = ("sign in", "sign-in", "log in", "login", "sign up", "create account")

_PURCHASE_URL = re.compile(
    r"/(checkout|buy/spc|gp/buy|payments?|pay|place-?order|order/confirm)(/|\?|$|\.)", re.I
)
_AUTH_URL = re.compile(r"/(ap/signin|signin|sign-in|login|account/login)(/|\?|$|\.)", re.I)


class GuardrailViolation(RuntimeError):
    """The agent attempted an action that guardrails forbid."""


def _normalise(text: str) -> str:
    return " ".join(str(text or "").lower().split())


def check_label(label: str, task: Any = None) -> None:
    """Raise if a click target's visible label is a purchase or sign-in control."""
    text = _normalise(label)
    if not text or len(text) > 60:  # long text is a container, not a control
        return
    for phrase in _PURCHASE_LABELS:
        if phrase in text:
            raise GuardrailViolation(f"purchase control refused: {label.strip()[:60]!r}")
    for phrase in _AUTH_LABELS:
        if re.search(rf"\b{re.escape(phrase)}\b", text):
            raise GuardrailViolation(f"sign-in control refused: {label.strip()[:60]!r}")


def check_url(url: str, task: Any = None) -> None:
    """Raise if ``url`` is a checkout/payment page, or a sign-in page the task disallows."""
    if _PURCHASE_URL.search(url or ""):
        raise GuardrailViolation(f"purchase page refused: {url}")
    if _AUTH_URL.search(url or "") and not getattr(task, "allow_manual_login", False):
        raise GuardrailViolation(f"sign-in page refused: {url}")


def check_typing(input_type: str) -> None:
    """Raise if the agent is about to type into a password field."""
    if str(input_type or "").lower() == "password":
        raise GuardrailViolation("typing into a password field refused")
