"""``python -m backend`` — run the API server."""
from __future__ import annotations

import os
import sys

import uvicorn


def main() -> None:
    for stream in (sys.stdout, sys.stderr):  # Indic text in logs on Windows consoles
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    # Binds to loopback by default: the API has no authentication and drives a browser.
    uvicorn.run(
        "backend.main:app",
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "8000")),
        log_level="info",
    )


if __name__ == "__main__":
    main()
