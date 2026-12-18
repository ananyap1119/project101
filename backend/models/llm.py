"""OpenAI-compatible chat client.

Works against any server that implements ``POST /chat/completions`` — OpenRouter
(the default), a local Ollama (``LLM_BASE_URL=http://localhost:11434/v1``), vLLM,
LM Studio, etc.

Agents build messages in Anthropic style (``{"type": "image", "source": ...}``
blocks); :func:`to_openai_messages` converts them to OpenAI ``image_url`` parts.

Token counts always come from the server's ``usage`` block — they are never
estimated here. Cost is taken from the server when it reports one (OpenRouter
does, via ``usage.cost``); otherwise it is derived from the price table in
:mod:`backend.models.pricing`, and is ``None`` when the model has no known price.
"""
from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Any

import httpx

from backend.config import Settings, get_settings
from backend.models.pricing import cost_usd

log = logging.getLogger(__name__)

_RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}
_MAX_ATTEMPTS = 3


class ModelError(RuntimeError):
    """A model call failed after retries (network, HTTP error, malformed body)."""


class ModelNotConfiguredError(ModelError):
    """No API key and no local endpoint — the caller cannot reach any model."""


@dataclass(frozen=True, slots=True)
class ModelResponse:
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: int
    cost_usd: float | None = None
    cost_inr: float = 0.0
    confidence: float = 1.0


def to_openai_messages(system: str, messages: list[dict]) -> list[dict]:
    """Convert (system, Anthropic-style messages) into an OpenAI messages list."""
    result: list[dict] = [{"role": "system", "content": system}]
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        if isinstance(content, str):
            result.append({"role": role, "content": content})
            continue
        if not isinstance(content, list):
            result.append({"role": role, "content": str(content)})
            continue
        parts: list[dict] = []
        for block in content:
            kind = block.get("type", "")
            if kind == "text":
                parts.append({"type": "text", "text": block.get("text", "")})
            elif kind == "image":
                src = block.get("source", {})
                if src.get("type") == "base64":
                    media = src.get("media_type", "image/png")
                    parts.append(
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{media};base64,{src.get('data', '')}"},
                        }
                    )
                elif src.get("type") == "url":
                    parts.append({"type": "image_url", "image_url": {"url": src.get("url", "")}})
        if parts:
            result.append({"role": role, "content": parts})
    return result


class ChatClient:
    """Thin async client with retries, timeouts and usage accounting."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        if not self.settings.llm_configured:
            raise ModelNotConfiguredError(
                "No model endpoint configured. Set OPENROUTER_API_KEY (or LLM_API_KEY), "
                "or point LLM_BASE_URL at a local OpenAI-compatible server such as Ollama."
            )
        headers = {"Content-Type": "application/json"}
        if self.settings.llm_api_key:
            headers["Authorization"] = f"Bearer {self.settings.llm_api_key}"
        if "openrouter.ai" in self.settings.llm_base_url:
            headers["X-Title"] = "project101"
        # TLS verification is always on. Behind a TLS-inspecting proxy, point
        # SSL_CERT_FILE at the proxy's CA bundle instead of disabling checks.
        self._http = httpx.AsyncClient(
            base_url=self.settings.llm_base_url,
            headers=headers,
            timeout=self.settings.llm_timeout_seconds,
            transport=transport,
        )

    async def aclose(self) -> None:
        await self._http.aclose()

    async def chat(
        self,
        *,
        system: str,
        messages: list[dict],
        model: str,
        max_tokens: int = 1024,
        json_mode: bool = False,
        temperature: float = 0.0,
        seed: int = 42,
    ) -> ModelResponse:
        payload: dict[str, Any] = {
            "model": model,
            "messages": to_openai_messages(system, messages),
            "max_tokens": max_tokens,
            "temperature": temperature,
            "seed": seed,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if "openrouter.ai" in self.settings.llm_base_url:
            payload["usage"] = {"include": True}  # ask OpenRouter for the billed cost
            if model.startswith("anthropic/"):
                # Anthropic needs provider pinning to accept base64 data-URL images.
                payload["provider"] = {"order": ["Anthropic"], "allow_fallbacks": False}
        payload.update(self.settings.llm_extra_body)

        started = time.perf_counter()
        data = await self._post_with_retries(payload, model)
        latency_ms = int((time.perf_counter() - started) * 1000)

        try:
            text = data["choices"][0]["message"].get("content") or ""
        except (KeyError, IndexError, TypeError, AttributeError) as exc:
            raise ModelError(f"{model}: malformed response body: {str(data)[:300]}") from exc
        usage = data.get("usage") or {}
        inp = int(usage.get("prompt_tokens") or 0)
        out = int(usage.get("completion_tokens") or 0)

        reported = usage.get("cost")
        usd = (
            float(reported)
            if isinstance(reported, (int, float))
            else cost_usd(model, inp, out, self.settings)
        )
        return ModelResponse(
            text=text,
            model=model,
            input_tokens=inp,
            output_tokens=out,
            latency_ms=latency_ms,
            cost_usd=usd,
            cost_inr=round((usd or 0.0) * self.settings.usd_to_inr, 6),
        )

    async def _post_with_retries(self, payload: dict[str, Any], model: str) -> dict[str, Any]:
        last_error = "no attempt made"
        for attempt in range(1, _MAX_ATTEMPTS + 1):
            try:
                response = await self._http.post("/chat/completions", json=payload)
            except httpx.HTTPError as exc:
                last_error = f"{type(exc).__name__}: {exc}"
            else:
                if response.is_success:
                    try:
                        return response.json()
                    except ValueError as exc:
                        raise ModelError(f"{model}: response was not JSON") from exc
                body = response.text[:300]
                if (
                    response.status_code == 400
                    and "response_format" in body
                    and "response_format" in payload
                ):
                    # Endpoint has no JSON mode; the prompts already ask for JSON.
                    payload = {k: v for k, v in payload.items() if k != "response_format"}
                    continue
                last_error = f"HTTP {response.status_code}: {body}"
                if response.status_code not in _RETRYABLE_STATUS:
                    break
            log.warning("model call failed (attempt %d/%d): %s", attempt, _MAX_ATTEMPTS, last_error)
            if attempt < _MAX_ATTEMPTS:
                await asyncio.sleep(0.5 * 2 ** (attempt - 1))
        raise ModelError(f"{model}: {last_error}")
