"""Headless Chromium session. `fetch` never raises for a bad page: it reports what went wrong."""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from types import TracebackType
from typing import Self
from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser

from playwright.async_api import Browser as PlaywrightBrowser
from playwright.async_api import BrowserContext, Page, Playwright, Response, Route, async_playwright
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import TimeoutError as PlaywrightTimeout

from .models import ErrorKind

log = logging.getLogger(__name__)

# Matched by address inside Chromium, so ordinary requests never wait for Python.
_HEAVY_FILES = re.compile(r"\.(png|jpe?g|gif|webp|avif|ico|mp4|webm|mov|mp3|woff2?|ttf|otf)([?#]|$)", re.I)
_CHALLENGE = re.compile(
    r"just a moment\.\.\.|attention required! \| cloudflare|verify(ing)? (that )?you are (a )?human"
    r"|checking your browser|enable javascript and cookies to continue|unusual traffic"
    r"|request unsuccessful\. incapsula|pardon our interruption|access denied",
    re.I,
)
_SOFT_404 = re.compile(r"\b404\b|page (could )?not (be )?found", re.I)
_LOAD_MORE = re.compile(r"^\s*(load|show) more\s*$", re.I)
_MAX_WAIT_SECONDS = 15.0
_CLOSE_SECONDS = 5.0
_RENDER_SECONDS = 20.0  # Allowance for scripts, scrolling and 'load more' after navigation.


@dataclass(frozen=True)
class FetchResult:
    url: str
    html: str | None = None
    error: ErrorKind | None = None
    detail: str | None = None


class Browser:
    """Use as `async with Browser(timeout) as browser: await browser.fetch(url)`."""

    def __init__(self, timeout_seconds: float = 20.0, launch_args: Sequence[str] = (), retry_delay: float = 2.0) -> None:
        self._timeout_ms = timeout_seconds * 1000
        self._launch_args = list(launch_args)
        self._retry_delay = retry_delay
        self._robots: dict[str, RobotFileParser] = {}
        self._playwright: Playwright | None = None
        self._browser: PlaywrightBrowser | None = None
        self._context: BrowserContext | None = None
        self._start_lock = asyncio.Lock()

    async def __aenter__(self) -> Self:
        self._playwright = await async_playwright().start()
        try:
            await self._open_context()
        except BaseException:
            await self._playwright.stop()
            raise
        return self

    async def __aexit__(self, kind: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None) -> None:
        try:
            if self._browser:
                async with asyncio.timeout(_CLOSE_SECONDS):
                    await self._browser.close()
        except (PlaywrightError, TimeoutError) as error:
            log.debug("Could not close the browser: %r", error)
        finally:
            if self._playwright:
                await self._playwright.stop()

    async def _open_context(self) -> BrowserContext:
        """Return a live context, starting Chromium again if it has crashed."""
        assert self._playwright, "use 'async with Browser()'"
        async with self._start_lock:  # Pages load in parallel; restart only once.
            if self._context is None or self._browser is None or not self._browser.is_connected():
                self._browser = await self._playwright.chromium.launch(args=self._launch_args)
                self._context = await self._browser.new_context(locale="en-US", viewport={"width": 1366, "height": 900})
                self._context.set_default_timeout(self._timeout_ms)
                await self._context.route(_HEAVY_FILES, _abort)
        return self._context

    async def fetch(self, url: str) -> FetchResult:
        """Load a page and return its rendered HTML, retrying temporary failures once."""
        if not await self._allowed(url):
            return FetchResult(url, error=ErrorKind.ROBOTS, detail="robots.txt does not allow this page")
        result, wait = await self._attempt(url)
        if wait is not None:
            log.info("  %s: %s, retrying in %.0fs", url, result.detail, wait)
            await asyncio.sleep(wait)
            result, _ = await self._attempt(url)
        return result

    async def _attempt(self, url: str) -> tuple[FetchResult, float | None]:
        """One load. The second value is how long to wait before a retry, or None for no retry."""
        page: Page | None = None
        try:
            async with asyncio.timeout(self._timeout_ms / 1000 + _RENDER_SECONDS):
                page = await (await self._open_context()).new_page()
                return await self._load(page, url)
        except (PlaywrightTimeout, TimeoutError):
            detail = f"no usable page within {self._timeout_ms / 1000:g}s"
            return FetchResult(url, error=ErrorKind.TIMEOUT, detail=detail), self._retry_delay
        except PlaywrightError as error:
            detail = error.message.splitlines()[0][:200]
            permanent = re.search(r"ERR_(NAME_NOT_RESOLVED|CERT|SSL|INVALID)|Download is starting", detail)
            return FetchResult(url, error=ErrorKind.NETWORK, detail=detail), None if permanent else self._retry_delay
        finally:
            if page:
                try:
                    async with asyncio.timeout(_CLOSE_SECONDS):
                        await page.close()
                except (PlaywrightError, TimeoutError) as error:
                    log.debug("Could not close page: %r", error)

    async def _load(self, page: Page, url: str) -> tuple[FetchResult, float | None]:
        response = await page.goto(url, wait_until="domcontentloaded")
        wait = _retry_wait(response, self._retry_delay)
        problem = await self._classify(page, response)
        if problem:
            return FetchResult(page.url, error=problem[0], detail=problem[1]), wait
        await _settle(page)
        if len((await page.inner_text("body")).strip()) < 50:
            return FetchResult(page.url, error=ErrorKind.EMPTY, detail="page has no readable text"), None
        return FetchResult(page.url, html=await page.content()), None

    async def _classify(self, page: Page, response: Response | None) -> tuple[ErrorKind, str] | None:
        status = response.status if response else 200
        title = await page.title()
        if status in (404, 410):
            return ErrorKind.NOT_FOUND, f"HTTP {status}"
        if status in (401, 403, 429):
            return ErrorKind.BLOCKED, f"HTTP {status}"
        body = await page.evaluate("() => document.body ? document.body.innerText.slice(0, 1500) : ''")
        # Real pages mention these phrases too, so only trust them in a title or on a short page.
        if _CHALLENGE.search(title) or (len(body) < 1000 and _CHALLENGE.search(body)):
            return ErrorKind.BLOCKED, f"bot check page (HTTP {status})"
        if status >= 400:
            return ErrorKind.HTTP_ERROR, f"HTTP {status}"
        if _SOFT_404.search(title):
            return ErrorKind.NOT_FOUND, "page says it was not found"
        return None

    async def _allowed(self, url: str) -> bool:
        """Follow robots.txt. A missing or unreadable file allows everything."""
        parts = urlsplit(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        if origin not in self._robots:
            rules = RobotFileParser()
            lines: list[str] = []
            try:
                context = await self._open_context()
                response = await context.request.get(f"{origin}/robots.txt", timeout=min(self._timeout_ms, 8000))
                if response.ok and "html" not in response.headers.get("content-type", ""):
                    lines = (await response.text()).splitlines()
            except (PlaywrightError, UnicodeDecodeError) as error:
                log.debug("No robots.txt for %s: %s", origin, error)
            rules.parse(lines)
            self._robots[origin] = rules
        return self._robots[origin].can_fetch("*", url)


def _retry_wait(response: Response | None, default: float) -> float | None:
    if response is None or not (response.status == 429 or response.status >= 500):
        return None
    try:
        return min(max(float(response.headers.get("retry-after", default)), 0), _MAX_WAIT_SECONDS)
    except ValueError:
        return default


async def _abort(route: Route) -> None:
    try:
        await route.abort()
    except PlaywrightError:
        pass  # The page closed while the request was in flight.


async def _settle(page: Page) -> None:
    """Let scripts finish, scroll to load lazy sections and open 'load more' lists."""
    await _wait_for_quiet(page, 5000)
    await page.evaluate(
        """async () => {
            for (let y = 0, n = 0; y < document.body.scrollHeight && n < 25; y += 900, n++) {
                window.scrollTo(0, y);
                await new Promise(done => setTimeout(done, 40));
            }
        }"""
    )
    for _ in range(3):
        button = page.get_by_role("button", name=_LOAD_MORE).first
        try:
            if not await button.is_visible():
                break
            await button.click(timeout=1500)
        except PlaywrightError:
            break
        await _wait_for_quiet(page, 2000)
    await _wait_for_quiet(page, 1500)


async def _wait_for_quiet(page: Page, timeout_ms: float) -> None:
    try:
        await page.wait_for_load_state("networkidle", timeout=timeout_ms)
    except PlaywrightTimeout:
        pass  # Analytics can keep a page busy for ever; use what has rendered.
