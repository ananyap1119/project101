"""FastAPI application.

    python -m backend            # serves on http://127.0.0.1:8000

Routes:
  /health                         liveness + what is configured
  /run, /status, /trace, /stream  live agent runs (SSE on /stream/{run_id})
  /voice, /voice/reply            voice pipeline (needs SARVAM_API_KEY)
  /bench/*                        benchmark: start, stream over SSE, saved results
"""
from __future__ import annotations

import logging
import shutil
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.api import bench, runs, voice
from backend.api.bench import BenchManager
from backend.api.state import RunRegistry
from backend.config import get_settings


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    yield
    manager: BenchManager = app.state.bench
    if manager.running and manager.task is not None:
        manager.task.cancel()
    sarvam = getattr(app.state, "sarvam", None)
    if sarvam is not None:
        await sarvam.aclose()


def create_app() -> FastAPI:
    settings = get_settings()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    app = FastAPI(title="project101", version="0.2.0", lifespan=lifespan)
    app.state.runs = RunRegistry()
    app.state.bench = BenchManager()
    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=settings.cors_origin_regex,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    @app.get("/health")
    async def health() -> dict[str, Any]:
        current = get_settings()
        return {
            "status": "ok",
            "model_configured": current.llm_configured,
            "voice_configured": bool(current.sarvam_api_key),
            "ffmpeg_available": shutil.which("ffmpeg") is not None,
        }

    app.include_router(runs.router)
    app.include_router(voice.router)
    app.include_router(bench.router)
    return app


app = create_app()
