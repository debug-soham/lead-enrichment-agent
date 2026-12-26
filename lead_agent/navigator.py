"""The agent loop: look at what is known, choose links, open them, repeat."""

from __future__ import annotations

import asyncio
import logging
from typing import Protocol
from urllib.parse import urlsplit

from . import prompts
from .browser import FetchResult
from .cleaner import CleanPage, clean_page, estimate_tokens
from .llm import LLM, LLMUnavailable, RequestTooLarge
from .models import ErrorKind, NextAction, PageRecord, Usage
from .urls import Link, guess_links, page_key, rank_links, same_site

log = logging.getLogger(__name__)

_LINKS_SHOWN = 25
_PAGES_PER_STEP = 3


class Fetcher(Protocol):
    async def fetch(self, url: str) -> FetchResult: ...


class SiteCrawl:
    """Pages read so far for one domain, and the links still open."""

    def __init__(self, domain: str, fetcher: Fetcher, max_pages: int) -> None:
        self.domain = domain
        self.site = domain  # Differs from `domain` when the homepage redirects elsewhere.
        self.pages: list[CleanPage] = []
        self.records: list[PageRecord] = []
        self._fetcher = fetcher
        self._max_pages = max_pages
        self._visited: set[str] = set()
        self._links: dict[str, Link] = {}
        self._seen_lines: set[str] = set()

    async def open_home(self) -> bool:
        """Try the usual homepage addresses. False if none of them can be read."""
        for url in (f"https://{self.domain}", f"https://www.{self.domain}", f"http://{self.domain}"):
            result = await self._fetcher.fetch(url)
            if result.html is not None and not same_site(result.url, self.domain):
                self.site = (urlsplit(result.url).hostname or "").removeprefix("www.")
            self._add(result)
            if self.pages:
                home = self.pages[0].url
                self._links |= {page_key(link.url): link for link in guess_links(self._links.values(), home)}
                return True
            if result.error in (ErrorKind.BLOCKED, ErrorKind.ROBOTS):
                break  # The site answered and said no; do not keep knocking.
        return False

    async def explore(self, llm: LLM | None, usage: Usage, max_steps: int) -> str | None:
        """Run the loop. Returns a warning if the model could not be used."""
        warning = None
        for step in range(1, max_steps + 1):
            room = self._max_pages - len(self.records)
            options = self.open_links()[:_LINKS_SHOWN]
            if room <= 0 or not options:
                break
            picks = options[:_PAGES_PER_STEP]
            if llm:
                try:
                    decision = await llm.extract(prompts.NAVIGATE, self._describe(options), NextAction, usage, 600)
                    chosen = [options[i] for i in dict.fromkeys(decision.link_ids) if 0 <= i < len(options)]
                    if decision.action == "finish" or not chosen:
                        if step > 1:
                            log.info("  Step %d: finished. %s", step, decision.reason)
                            break
                    else:
                        picks = chosen[:_PAGES_PER_STEP]
                        log.info("  Step %d: %s", step, decision.reason)
                except (LLMUnavailable, RequestTooLarge) as error:
                    warning, llm = f"Page choice fell back to link ranking: {error}", None
            await self.open([link.url for link in picks[:room]])
        return warning

    def open_links(self) -> list[Link]:
        links = [link for key, link in self._links.items() if key not in self._visited]
        return sorted(links, key=lambda link: (-link.score, len(link.url), link.url))

    async def open(self, urls: list[str]) -> None:
        self._visited |= {page_key(url) for url in urls}
        for result in await asyncio.gather(*(self._fetcher.fetch(url) for url in urls)):
            self._add(result)

    def _add(self, result: FetchResult) -> None:
        if result.html is None:
            log.info("  %-16s %s (%s)", result.error, result.url, result.detail)
            self.records.append(PageRecord(url=result.url, error=result.error, detail=result.detail))
            self._visited.add(page_key(result.url))
            return
        if any(page_key(page.url) == page_key(result.url) for page in self.pages):
            log.info("  duplicate        %s", result.url)
            return
        page = clean_page(result.html, result.url, self._seen_lines)
        tokens = estimate_tokens(page.text)
        log.info("  read             %s (%d -> %d tokens)", page.url, estimate_tokens(result.html), tokens)
        self.pages.append(page)
        self.records.append(PageRecord(url=page.url, title=page.title, tokens=tokens))
        self._visited.add(page_key(page.url))
        for link in rank_links(page.links, self.site):
            self._links.setdefault(page_key(link.url), link)

    def _describe(self, options: list[Link]) -> str:
        emails = list(dict.fromkeys(e for page in self.pages for e in page.emails))
        read = "\n".join(f"- {page.url} | {page.title[:80]}" for page in self.pages)
        failed = ", ".join(r.url for r in self.records if r.error) or "none"
        links = "\n".join(f"{i}: {link.url} | {link.text}" for i, link in enumerate(options))
        read, links = (text.replace("</evidence", "< /evidence") for text in (read, links))
        return (
            f"Domain: {self.domain}\nPages that failed: {failed}\nEmails found: {', '.join(emails[:10]) or 'none'}\n"
            f"<evidence>\nPages read:\n{read}\n\nLinks (id: url | text):\n{links}\n</evidence>"
        )
