"""Tavily web search, used only for what the company's own site does not say."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import httpx

from .cleaner import normalize_linkedin
from .extractor import fold
from .models import Usage

log = logging.getLogger(__name__)

_ENDPOINT = "https://api.tavily.com/search"


class SearchUnavailable(Exception):
    """Search cannot be used now. The run continues without it."""


@dataclass(frozen=True)
class SearchHit:
    title: str
    url: str
    content: str


class TavilySearch:
    def __init__(self, api_key: str, client: httpx.AsyncClient | None = None) -> None:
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
        try:
            response = await self._client.post(_ENDPOINT, json=body, headers=self._headers)
            response.raise_for_status()
            results = response.json()["results"]
            hits = [SearchHit(str(r.get("title") or ""), str(r["url"]), str(r.get("content") or "")) for r in results]
        except httpx.HTTPStatusError as error:
            reason = f"Tavily returned HTTP {error.response.status_code}"
            if error.response.status_code < 500:  # Bad key or used-up quota: every later call would fail too.
                self._down_reason = reason
            raise SearchUnavailable(reason) from error
        except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError) as error:
            raise SearchUnavailable(f"Tavily search failed ({type(error).__name__})") from error
        usage.search_requests += 1
        return hits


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
