"""Trajectory summarisation for the DOM-grounded agent.

Every ``SUMMARIZE_EVERY`` steps the older turns of the conversation are
compressed by a cheap model into one compact JSON state object; the most recent
``KEEP_RAW`` turns stay verbatim. This keeps the prompt bounded on long tasks.
The summarisation call is a real model call and is returned to the caller so
its tokens and cost are counted like any other.
"""
from __future__ import annotations

import json
import re
from typing import Any, Protocol

from backend.models.llm import ModelError, ModelResponse

SUMMARIZE_EVERY = 4
KEEP_RAW = 2  # most recent turns (user + assistant pairs) kept verbatim

_SYSTEM = """\
You compress a web-navigation agent's history.
Given its recent steps, return ONLY a JSON object with this schema:
{
  "visited_pages": ["URLs or page names"],
  "key_extracted_data": {"field": "value"},
  "progress": "one sentence on what has been achieved toward the goal",
  "last_action_result": "what the last action produced",
  "blockers": ["obstacles, or an empty list"]
}
"""


class _CheapModel(Protocol):
    async def cheap(self, *, system: str, user: str, max_tokens: int = 500) -> ModelResponse: ...


def _turns_to_text(turns: list[dict]) -> str:
    return "\n".join(f"[{t.get('role', '?').upper()}] {str(t.get('content', ''))[:400]}" for t in turns)


def _parse_summary(text: str) -> dict[str, Any] | None:
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).strip()
    if text.startswith("```"):
        text = "\n".join(text.split("\n")[1:]).rstrip("`").strip()
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


async def maybe_summarise(
    conversation: list[dict], step: int, model: _CheapModel
) -> tuple[list[dict], ModelResponse | None]:
    """Return (conversation, model_response); unchanged and ``None`` when not due.

    If the summarisation call fails or returns junk, the conversation is left
    untouched — losing compression is better than losing history.
    """
    keep = KEEP_RAW * 2
    if step % SUMMARIZE_EVERY != 0 or len(conversation) <= keep:
        return conversation, None
    older, recent = conversation[:-keep], conversation[-keep:]
    try:
        resp = await model.cheap(
            system=_SYSTEM,
            user=f"Summarise these {len(older)} turns.\n\n{_turns_to_text(older)}",
            max_tokens=400,
        )
    except ModelError:
        return conversation, None
    summary = _parse_summary(resp.text)
    if summary is None:
        return conversation, resp
    # Fold the summary into the oldest kept user turn so roles keep alternating.
    header = "[SUMMARY OF EARLIER STEPS]\n" + json.dumps(summary, ensure_ascii=False)
    first = {**recent[0], "content": f"{header}\n\n{recent[0]['content']}"}
    return [first, *recent[1:]], resp
