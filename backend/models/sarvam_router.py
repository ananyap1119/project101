"""Drive the DOM-grounded agent with Sarvam's chat model.

Used for voice runs when no general LLM endpoint is configured: the agent then
needs only ``SARVAM_API_KEY``. It exposes the same surface as
:class:`backend.models.router.ModelRouter` but has a single text-only tier.
"""
from __future__ import annotations

from backend.models.llm import ModelResponse
from backend.models.router import TIER_DEFAULT, CascadeStats, RouteDecision
from backend.models.sarvam import SarvamClient


class SarvamActionRouter:
    def __init__(self, client: SarvamClient | None = None) -> None:
        self.client = client or SarvamClient()
        self.stats = CascadeStats()

    def decide(self, **_: object) -> RouteDecision:
        self.stats.tier_calls[TIER_DEFAULT] += 1
        self.stats.models[TIER_DEFAULT] = self.client.model
        return RouteDecision(
            tier=TIER_DEFAULT, model=self.client.model, reason="sarvam_only", needs_vision=False
        )

    async def call(
        self,
        *,
        decision: RouteDecision,
        system: str,
        messages: list[dict],
        max_tokens: int | None = None,
    ) -> ModelResponse:
        turns = []
        for message in messages:
            content = message.get("content", "")
            if isinstance(content, list):  # drop image blocks: Sarvam chat is text-only
                content = " ".join(
                    str(part.get("text", "")) for part in content if part.get("type") == "text"
                )
            turns.append(f"{message.get('role', 'user')}: {content}")
        return await self.client.chat(
            system=system,
            user="\n\n".join(turns),
            max_tokens=max_tokens or decision.max_tokens,
            temperature=0.0,
        )

    async def cheap(self, *, system: str, user: str, max_tokens: int = 500) -> ModelResponse:
        return await self.client.chat(system=system, user=user, max_tokens=max_tokens, temperature=0.0)
