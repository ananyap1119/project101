"""Shared Playwright browser lifecycle for both agents.

One place owns launch, popup-following and teardown so that a missing browser
binary, a crashed page or a hung close cannot leak a Chromium process or surface
as an unreadable stack trace.
"""
from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from pathlib import Path

from playwright.async_api import BrowserContext, Page, async_playwright
from playwright.async_api import Error as PlaywrightError

log = logging.getLogger(__name__)

VIEWPORT = {"width": 1280, "height": 800}
NAVIGATION_TIMEOUT_MS = 30_000
_CLOSE_TIMEOUT_S = 10


class BrowserUnavailableError(RuntimeError):
    """Chromium could not be launched (usually: browser binaries not installed)."""


class BrowserSession:
    """A context plus its *current* page (new tabs are followed automatically)."""

    def __init__(self, context: BrowserContext, page: Page) -> None:
        self.context = context
        self.page = page
        context.on("page", self._on_new_page)

    def _on_new_page(self, popup: Page) -> None:
        # Sites such as NTES open results in a new tab; keep acting on the newest one.
        self.page = popup

    async def goto(self, url: str) -> None:
        await self.page.goto(url, wait_until="domcontentloaded", timeout=NAVIGATION_TIMEOUT_MS)

    async def settle(self, timeout_ms: int = 8_000) -> None:
        """Wait for the current page to finish loading; never raises."""
        with suppress(PlaywrightError, asyncio.TimeoutError):
            await self.page.wait_for_load_state("domcontentloaded", timeout=timeout_ms)

    async def body_text(self) -> str:
        """Visible text of the current page; empty string mid-navigation."""
        try:
            return await self.page.inner_text("body", timeout=5_000)
        except PlaywrightError:
            return ""


@asynccontextmanager
async def open_browser(
    *,
    headed: bool = False,
    profile_dir: str | Path | None = None,
    slow_mo_ms: int = 0,
) -> AsyncIterator[BrowserSession]:
    """Launch Chromium and yield a :class:`BrowserSession`; always tears down.

    ``profile_dir`` launches a persistent profile (used by the commerce tasks so
    a login the user completed by hand survives between runs).
    """
    try:
        playwright = await async_playwright().start()
    except Exception as exc:  # driver missing / event-loop mismatch
        raise BrowserUnavailableError(f"Playwright failed to start: {exc}") from exc

    browser = None
    context: BrowserContext | None = None
    try:
        try:
            if profile_dir:
                Path(profile_dir).mkdir(parents=True, exist_ok=True)
                context = await playwright.chromium.launch_persistent_context(
                    str(profile_dir),
                    headless=not headed,
                    slow_mo=slow_mo_ms,
                    viewport=VIEWPORT,
                )
            else:
                browser = await playwright.chromium.launch(headless=not headed, slow_mo=slow_mo_ms)
                context = await browser.new_context(viewport=VIEWPORT)
        except PlaywrightError as exc:
            hint = ""
            if "Executable doesn't exist" in str(exc):
                hint = " Run `python -m playwright install chromium` first."
            raise BrowserUnavailableError(f"Chromium failed to launch.{hint} ({exc})") from exc

        context.set_default_timeout(10_000)
        page = context.pages[0] if context.pages else await context.new_page()
        yield BrowserSession(context, page)
    finally:
        for closer in (context, browser):
            if closer is not None:
                with suppress(Exception):
                    await asyncio.wait_for(closer.close(), timeout=_CLOSE_TIMEOUT_S)
        with suppress(Exception):
            await asyncio.wait_for(playwright.stop(), timeout=_CLOSE_TIMEOUT_S)
