"""Tavily web search, used only for what the company's own site does not say."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from typing import Any

import httpx

from .cleaner import normalize_linkedin
from .extractor import fold
from .models import Usage

log = logging.getLogger(__name__)

_ENDPOINT = "https://api.tavily.com/search"
_MAX_ATTEMPTS = 3
_PERMANENT = {401, 403, 432, 433}  # Bad key or used-up quota: every later call would fail too.


class SearchUnavailable(Exception):
    """Search cannot be used now. The run continues without it."""


@dataclass(frozen=True)
class SearchHit:
    title: str
    url: str
    content: str


class TavilySearch:
    def __init__(
        self,
        api_key: str,
        client: httpx.AsyncClient | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._sleep = sleep
        self._client = client or httpx.AsyncClient(timeout=20)
        self._headers = {"Authorization": f"Bearer {api_key}"}
        self._down_reason: str | None = None

    async def close(self) -> None:
        await self._client.aclose()

    async def search(self, query: str, usage: Usage, domains: Iterable[str] = (), limit: int = 5) -> list[SearchHit]:
        if self._down_reason:
            raise SearchUnavailable(self._down_reason)
        body: dict[str, Any] = {"query": query, "max_results": limit, "search_depth": "basic"}
        if domains:
            body["include_domains"] = list(domains)
        reason = ""
        for attempt in range(1, _MAX_ATTEMPTS + 1):
            try:
                response = await self._client.post(_ENDPOINT, json=body, headers=self._headers)
                if response.is_success:
                    hits = [
                        SearchHit(str(r.get("title") or ""), str(r["url"]), str(r.get("content") or ""))
                        for r in response.json()["results"]
                    ]
                    usage.search_requests += 1
                    return hits
                reason = f"Tavily returned HTTP {response.status_code}: {response.text[:150]}"
                if response.status_code in _PERMANENT:
                    self._down_reason = reason
                    break
            except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError) as error:
                reason = f"Tavily search failed ({type(error).__name__})"
            if attempt < _MAX_ATTEMPTS:
                log.info("  %s, trying again", reason)
                await self._sleep(1.5 * attempt)
        raise SearchUnavailable(reason)


def match_linkedin(name: str, company: str, hits: Iterable[SearchHit]) -> str | None:
    """First personal profile that is headed by this name and mentions the company."""
    wanted = fold(name).split()
    if len(wanted) < 2:
        return None
    for hit in hits:
        profile = normalize_linkedin(hit.url)
        # Some results have only the address as title; the page text then starts with the name.
        # A name further down is someone else's profile that merely mentions this person.
        headings = (fold(hit.title).split(), fold(hit.content[:200]).split())
        if not profile or not any(h[:1] == wanted[:1] and wanted[-1] in h[1:4] for h in headings):
            continue
        if f" {fold(company)} " in f" {fold(f'{hit.title} {hit.content}')} ":
            return profile
    return None
