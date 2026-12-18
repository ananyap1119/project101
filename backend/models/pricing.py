"""Per-model list prices, used only when the server does not report a cost.

Prices are (input, output) in USD per million tokens. They are a snapshot of
public list prices and go stale — override them with LLM_PRICE_IN_USD_PER_MTOK /
LLM_PRICE_OUT_USD_PER_MTOK, or prefer OpenRouter, which reports the billed cost
of every call. A model with no known price has cost ``None`` ("n/a"), never a
guessed fallback.
"""
from __future__ import annotations

from backend.config import Settings

PRICES_USD_PER_MTOK: dict[str, tuple[float, float]] = {
    "anthropic/claude-sonnet-4-5": (3.000, 15.000),
    "qwen/qwen3-vl-235b-a22b-instruct": (0.200, 0.880),
    "qwen/qwen3-vl-235b-a22b-thinking": (0.260, 2.600),
    "qwen/qwen3-vl-32b-instruct": (0.104, 0.416),
    "deepseek/deepseek-v3.2": (0.252, 0.378),
    "deepseek/deepseek-v3.2-exp": (0.270, 0.410),
    "qwen/qwen3-next-80b-a3b-thinking": (0.098, 0.780),
    "qwen/qwen3-235b-a22b": (0.455, 1.820),
}


def price_for(model: str, settings: Settings) -> tuple[float, float] | None:
    if settings.price_in_usd_per_mtok is not None and settings.price_out_usd_per_mtok is not None:
        return settings.price_in_usd_per_mtok, settings.price_out_usd_per_mtok
    return PRICES_USD_PER_MTOK.get(model)


def cost_usd(model: str, input_tokens: int, output_tokens: int, settings: Settings) -> float | None:
    price = price_for(model, settings)
    if price is None:
        return None
    return round((input_tokens * price[0] + output_tokens * price[1]) / 1_000_000, 8)
