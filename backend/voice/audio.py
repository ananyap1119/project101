"""Audio preparation for speech-to-text.

Browsers record WebM/Opus or MP4/AAC; Saarika is most reliable with 16 kHz mono
WAV, so anything that is not already WAV is transcoded with ffmpeg. ffmpeg is
found on PATH (or at ``FFMPEG_PATH``) — no machine-specific install location is
assumed.
"""
from __future__ import annotations

import asyncio
import logging
import os
import shutil
import subprocess
import tempfile
from contextlib import suppress
from pathlib import Path

log = logging.getLogger(__name__)

MAX_AUDIO_BYTES = 10 * 1024 * 1024
MAX_AUDIO_SECONDS = 15


class AudioConversionError(RuntimeError):
    """The uploaded audio could not be converted to WAV."""


def ffmpeg_executable() -> str | None:
    return os.environ.get("FFMPEG_PATH", "").strip() or shutil.which("ffmpeg")


_SAARIKA_NATIVE_EXTS = {".wav"}
_SAARIKA_NATIVE_MIMES = {
    "audio/wav",
    "audio/x-wav",
    "audio/wave",
}



def uploaded_audio_format(content_type_header: str | None, filename: str | None) -> tuple[str, str, str]:
    content_type = (content_type_header or "").split(";", 1)[0].strip().lower()
    suffix = Path(filename or "").suffix.lower()
    if not suffix and content_type:
        mime_exts = {
            "audio/aac": ".aac",
            "audio/flac": ".flac",
            "audio/m4a": ".m4a",
            "audio/mp4": ".mp4",
            "audio/mpeg": ".mp3",
            "audio/ogg": ".ogg",
            "audio/opus": ".opus",
            "audio/wav": ".wav",
            "audio/webm": ".webm",
            "audio/x-wav": ".wav",
            "audio/wave": ".wav",
            "video/webm": ".webm",
        }
        suffix = mime_exts.get(content_type, "")
    if not suffix or len(suffix) > 10 or not suffix[1:].replace("-", "").isalnum():
        suffix = ".audio"
    label = suffix.lstrip(".") or content_type or "unknown"
    return content_type, suffix, label


def _needs_wav_transcode(content_type: str, suffix: str) -> bool:
    if suffix in _SAARIKA_NATIVE_EXTS or content_type in _SAARIKA_NATIVE_MIMES:
        return False
    return True



def _transcode_audio_to_wav(audio_bytes: bytes, suffix: str, input_label: str) -> bytes:
    in_path = ""
    out_path = ""
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as src:
            src.write(audio_bytes)
            in_path = src.name
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as dst:
            out_path = dst.name

        ffmpeg = ffmpeg_executable()
        if ffmpeg is None:
            raise AudioConversionError(
                "ffmpeg is required to convert browser audio but was not found on PATH "
                "(set FFMPEG_PATH or install ffmpeg)"
            )
        log.info("transcoding %s -> wav (16 kHz mono)", input_label)
        result = subprocess.run(
            [
                ffmpeg,
                "-y",
                "-i",
                in_path,
                "-t",
                str(MAX_AUDIO_SECONDS),
                "-ar",
                "16000",
                "-ac",
                "1",
                "-c:a",
                "pcm_s16le",
                out_path,
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if result.returncode != 0:
            log.warning("ffmpeg failed: %s", result.stderr.strip()[-400:])
            raise AudioConversionError("audio format conversion failed")

        return Path(out_path).read_bytes()
    except FileNotFoundError as exc:
        raise AudioConversionError("ffmpeg could not be executed") from exc
    except subprocess.TimeoutExpired as exc:
        raise AudioConversionError("audio format conversion timed out") from exc
    finally:
        for path in (in_path, out_path):
            if path:
                with suppress(OSError):
                    os.unlink(path)


async def prepare_audio_for_stt(
    audio_bytes: bytes, content_type_header: str | None, filename: str | None
) -> bytes:
    """Return WAV bytes ready for Saarika (transcoding off the event loop if needed)."""
    content_type, suffix, label = uploaded_audio_format(content_type_header, filename)
    if not _needs_wav_transcode(content_type, suffix):
        return audio_bytes
    return await asyncio.to_thread(_transcode_audio_to_wav, audio_bytes, suffix, label)
