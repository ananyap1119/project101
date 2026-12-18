"""Model cascade router for the DOM-grounded agent.

Tier 0 — cheap text model      : default
Tier 1 — stronger text model   : one failed action, or two unparseable replies
Tier 2 — vision model          : empty DOM, or two consecutive failures
Tier 3 — strongest vision model: three or more consecutive failures

Tier model ids come from ``CASCADE_TIER{0..3}_MODEL`` (see ``.env.example``).
Passing ``single_model`` pins every call to one model — the benchmark does this
so both agents are compared on the same model.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

from backend.config import Settings, get_settings
from backend.models.llm import ChatClient, ModelResponse

log = logging.getLogger(__name__)

TIER_DEFAULT = 0
TIER_STRONG_TEXT = 1
TIER_VISION = 2
TIER_LAST_RESORT = 3


@dataclass
class RouteDecision:
    tier: int
    model: str
    reason: str
    needs_vision: bool
    max_tokens: int = 1024
    json_mode: bool = True


@dataclass
class CascadeStats:
    tier_calls: list[int] = field(default_factory=lambda: [0, 0, 0, 0])
    models: list[str] = field(default_factory=lambda: ["", "", "", ""])

    @property
    def total(self) -> int:
        return sum(self.tier_calls)

    def ratio_str(self) -> str:
        total = self.total
        if not total:
            return "no calls yet"
        return ", ".join(
            f"{calls}/{total} {self.models[tier] or f'tier{tier}'}"
            for tier, calls in enumerate(self.tier_calls)
            if calls
        )


class ModelRouter:
    def __init__(
        self,
        client: ChatClient | None = None,
        *,
        settings: Settings | None = None,
        single_model: str | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.client = client or ChatClient(self.settings)
        self.single_model = single_model
        self.stats = CascadeStats()

    def _model_for(self, tier: int) -> str:
        return self.single_model or self.settings.cascade_models[tier]

    def decide(
        self,
        *,
        cascade: bool = True,
        consecutive_failures: int = 0,
        consecutive_uncertain: int = 0,
        dom_element_count: int = -1,
    ) -> RouteDecision:
        if not cascade:
            tier, reason = TIER_DEFAULT, "cascade_disabled"
        elif consecutive_failures >= 3:
            tier, reason = TIER_LAST_RESORT, f"consecutive_failures:{consecutive_failures}"
        elif consecutive_failures == 2:
            tier, reason = TIER_VISION, "consecutive_failures:2"
        elif consecutive_failures == 1:
            tier, reason = TIER_STRONG_TEXT, "consecutive_failures:1"
        elif consecutive_uncertain >= 2:
            tier, reason = TIER_STRONG_TEXT, f"consecutive_uncertain:{consecutive_uncertain}"
        elif dom_element_count == 0:
            tier, reason = TIER_VISION, "dom_empty"
        else:
            tier, reason = TIER_DEFAULT, "default"

        decision = RouteDecision(
            tier=tier,
            model=self._model_for(tier),
            reason=reason,
            needs_vision=tier >= TIER_VISION,
            # JSON mode is requested only for the text tiers; the client drops
            # it automatically for endpoints that reject response_format.
            json_mode=tier < TIER_VISION,
        )
        self.stats.tier_calls[tier] += 1
        self.stats.models[tier] = decision.model
        log.debug("route tier=%d model=%s reason=%s", tier, decision.model, reason)
        return decision

    async def call(
        self,
        *,
        decision: RouteDecision,
        system: str,
        messages: list[dict],
        max_tokens: int | None = None,
    ) -> ModelResponse:
        return await self.client.chat(
            system=system,
            messages=messages,
            max_tokens=max_tokens if max_tokens is not None else decision.max_tokens,
            model=decision.model,
            json_mode=decision.json_mode,
        )

    async def cheap(self, *, system: str, user: str, max_tokens: int = 500) -> ModelResponse:
        """One tier-0 text call — used for summarisation and speculation."""
        return await self.client.chat(
            system=system,
            messages=[{"role": "user", "content": user}],
            max_tokens=max_tokens,
            model=self._model_for(TIER_DEFAULT),
            json_mode=True,
        )
