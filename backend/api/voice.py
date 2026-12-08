"""Voice pipeline: audio → transcript → intent → agent run → spoken reply."""
from __future__ import annotations

import logging
import uuid
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel

from backend.agents.optimized import Flags
from backend.api.runs import build_optimized_agent, execute_run
from backend.api.state import RunRegistry
from backend.config import get_settings
from backend.instrumentation.meter import RunMeter
from backend.models.sarvam import SarvamClient, SarvamNotConfiguredError
from backend.voice.audio import MAX_AUDIO_BYTES, AudioConversionError, prepare_audio_for_stt
from backend.voice.intents import MIN_INTENT_CONFIDENCE, build_task_from_intent, clarification_for

log = logging.getLogger(__name__)
router = APIRouter(tags=["voice"])


class VoiceReplyRequest(BaseModel):
    run_id: str
    success: bool
    reply_language: str = "hi-IN"
    task_type: str = "train_status"
    extracted_answer: str = ""
    user_question: str = ""


def _sarvam(http: Request) -> SarvamClient:
    """One shared Sarvam client per app; 503 if the key is missing."""
    client = getattr(http.app.state, "sarvam", None)
    if client is None:
        try:
            client = SarvamClient()
        except SarvamNotConfiguredError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        http.app.state.sarvam = client
    return client


def _clarify(transcript: str, intent: dict, message: str) -> dict[str, Any]:
    return {
        "run_id": None,
        "transcript": transcript,
        "intent": intent,
        "action": "clarification_needed",
        "clarification_message": message,
    }


@router.post("/voice")
async def voice_run(
    http: Request,
    audio: UploadFile = File(...),
    language_hint: str = Form(default="auto"),
) -> dict[str, Any]:
    """Transcribe a spoken request, work out the task, and start the agent."""
    settings = get_settings()
    sarvam = _sarvam(http)
    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="No audio was recorded. Hold the mic while speaking.")
    if len(audio_bytes) > MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail="Audio clip is too large.")

    try:
        wav_bytes = await prepare_audio_for_stt(audio_bytes, audio.content_type, audio.filename)
    except AudioConversionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    explicit_language = language_hint not in ("auto", "")
    try:
        transcription = await sarvam.saarika_transcribe(
            wav_bytes, language_hint if explicit_language else settings.default_voice_language
        )
    except Exception as exc:
        log.warning("transcription failed: %s", exc)
        raise HTTPException(status_code=502, detail=f"Transcription failed: {exc}") from exc

    transcript = transcription["transcript"]
    detected_language = transcription.get("language_detected") or settings.default_voice_language
    if not transcript:
        intent = {"task": "unknown", "reply_language": detected_language, "confidence": 0.0}
        return _clarify("", intent, "Sorry, I couldn't hear that. Please try again.")

    try:
        intent = await sarvam.extract_intent(transcript)
    except Exception as exc:
        log.warning("intent extraction failed: %s", exc)
        raise HTTPException(status_code=502, detail=f"Intent extraction failed: {exc}") from exc

    # An explicit language choice wins: romanised Hindi/Kannada is often
    # misclassified as English by text-only intent models.
    intent["reply_language"] = language_hint if explicit_language else detected_language
    task_type = intent.get("task", "unknown")
    try:
        confidence = float(intent.get("confidence") or 0.0)
    except (TypeError, ValueError):
        confidence = 0.0

    task = build_task_from_intent(intent) if confidence >= MIN_INTENT_CONFIDENCE else None
    if task is None:
        return _clarify(transcript, intent, clarification_for(task_type, intent))

    run_id = str(uuid.uuid4())
    meter = RunMeter(run_id, budget_cap_inr=settings.budget_cap_inr)
    agent = build_optimized_agent(meter, settings, Flags(summarization=True, cascade=True))
    registry: RunRegistry = http.app.state.runs
    registry.add(
        run_id,
        {"run_id": run_id, "task_type": task_type, "task_name": task.name, "status": "running", "trace": []},
        meter,
    )
    registry.spawn(execute_run(registry, run_id, meter, task, [agent]))
    return {
        "run_id": run_id,
        "transcript": transcript,
        "intent": intent,
        "action": "started",
        "clarification_message": None,
    }


@router.post("/voice/reply")
async def voice_reply(request: VoiceReplyRequest, http: Request) -> Response:
    """Phrase the result in the user's language and synthesise it as speech (WAV)."""
    sarvam = _sarvam(http)
    try:
        text = await sarvam.generate_voice_reply(
            task_type=request.task_type,
            result_snippet=request.extracted_answer,
            reply_language=request.reply_language,
            success=request.success,
            user_question=request.user_question,
        )
        audio_bytes = await sarvam.bulbul_synthesize(text, request.reply_language)
    except Exception as exc:
        log.warning("voice reply failed: %s", exc)
        raise HTTPException(status_code=502, detail=f"Voice reply failed: {exc}") from exc
    if not audio_bytes:
        raise HTTPException(status_code=502, detail="Text-to-speech returned no audio.")
    return Response(content=audio_bytes, media_type="audio/wav")
