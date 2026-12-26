"""One domain from start to finish, and the full run."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from .cleaner import CleanPage, find_emails
from .config import Settings
from .extractor import build_contacts, extract_people, extract_profile, fold
from .llm import LLM, LLMUnavailable, RequestTooLarge
from .models import DomainResult, Leader, ProfileExtraction, Usage
from .navigator import Fetcher, SiteCrawl
from .scoring import score
from .search import SearchHit, SearchUnavailable, match_linkedin
from .urls import normalize_domain, same_site

log = logging.getLogger(__name__)

_DOMAIN_TIMEOUT_SECONDS = 600
_MAX_LINKEDIN_LOOKUPS = 5
_TOP_ROLE = re.compile(r"founder|\bceo\b|chief executive|managing director|(?<!vice )\bpresident\b", re.I)


class Searcher(Protocol):
    async def search(self, query: str, usage: Usage, domains: Iterable[str] = (), limit: int = 5) -> list[SearchHit]: ...


class LeadPipeline:
    def __init__(self, settings: Settings, browser: Fetcher, llm: LLM | None, search: Searcher | None) -> None:
        self._settings = settings
        self._browser = browser
        self._llm = llm
        self._search = search

    async def run(self, domains: Sequence[str], output: Path) -> list[DomainResult]:
        """Process every domain in turn, saving after each one."""
        results: list[DomainResult] = []
        seen: set[str] = set()
        for raw in domains:
            try:
                domain = normalize_domain(raw)
            except ValueError as error:
                log.error("Skipping %r: %s", raw, error)
                results.append(DomainResult(domain=raw, warnings=[str(error)]))
                save(results, output, self._settings.model)
                continue
            if domain in seen:
                continue
            seen.add(domain)
            results.append(await self.enrich(domain))
            save(results, output, self._settings.model)
        return results

    async def enrich(self, domain: str) -> DomainResult:
        """Never raises for a failing site: whatever was found so far is returned."""
        log.info("%s", domain)
        started = time.monotonic()
        result = DomainResult(domain=domain)
        crawl = SiteCrawl(domain, self._browser, self._settings.max_pages)
        try:
            async with asyncio.timeout(_DOMAIN_TIMEOUT_SECONDS):
                await self._fill(result, crawl)
        except TimeoutError:
            result.warnings.append(f"Stopped after {_DOMAIN_TIMEOUT_SECONDS}s")
        except Exception as error:  # One bad site must never stop the run.
            log.exception("  Unexpected error on %s", domain)
            result.warnings.append(f"Unexpected error: {type(error).__name__}: {error}")
        result.pages = crawl.records
        result.data_confidence_score, result.confidence_breakdown = score(result, website_read=bool(crawl.pages))
        found_people_or_contacts = bool(result.contact_points or result.key_leadership)
        if result.company_overview and found_people_or_contacts:
            result.status = "success"
        elif result.company_overview or found_people_or_contacts:
            result.status = "partial"
        result.duration_seconds = round(time.monotonic() - started, 1)
        return result

    async def _fill(self, result: DomainResult, crawl: SiteCrawl) -> None:
        if await crawl.open_home():
            warning = await crawl.explore(self._llm, result.usage, self._settings.max_agent_steps)
            if warning:
                result.warnings.append(warning)
            if crawl.site != result.domain:
                result.warnings.append(f"{result.domain} redirects to {crawl.site}")
            pages = crawl.pages
        else:
            result.warnings.append(f"Website could not be read: {crawl.records[-1].detail}")
            pages = await self._pages_from_search(result)
        if not pages:
            return

        profile = await self._profile(result, pages)
        result.contact_points = build_contacts(profile, pages, (result.domain, crawl.site))
        source = "website" if crawl.pages else "search"
        company = result.company_name or result.domain.split(".")[0]
        try:
            if self._llm:
                result.key_leadership = await extract_people(
                    self._llm, company, pages, result.usage, self._settings.tokens_per_minute, source
                )
        except (LLMUnavailable, RequestTooLarge) as error:
            result.warnings.append(f"Leadership not extracted: {error}")
        await self._search_people(result, company)

    async def _profile(self, result: DomainResult, pages: Sequence[CleanPage]) -> ProfileExtraction | None:
        if not self._llm:
            return None
        try:
            profile = await extract_profile(
                self._llm, result.domain, pages, result.usage, self._settings.tokens_per_minute
            )
        except (LLMUnavailable, RequestTooLarge) as error:
            result.warnings.append(f"Overview not extracted: {error}")
            return None
        sentences = (profile.overview_sentence_1, profile.overview_sentence_2)
        sentences = tuple(s.strip().rstrip(".") + "." for s in sentences if s.strip(" ."))
        result.company_name = profile.company_name.strip() or None
        # The model likes non-breaking hyphens, which break text searches.
        result.company_overview = " ".join(sentences).replace("\u2011", "-") or None
        result.target_audience = (profile.target_audience or "").replace("\u2011", "-").strip() or None
        return profile

    async def _pages_from_search(self, result: DomainResult) -> list[CleanPage]:
        """Stand-in pages when the site blocks us: what a search engine already knows about it."""
        if not self._search:
            return []
        query = f"{result.domain} company overview, contact and leadership"
        try:
            hits = await self._search.search(query, result.usage, domains=[result.domain])
        except SearchUnavailable as error:
            result.warnings.append(f"Search skipped: {error}")
            return []
        hits = [hit for hit in hits if same_site(hit.url, result.domain)]
        return [CleanPage(hit.url, hit.title, hit.content, find_emails(hit.content)) for hit in hits]

    async def _search_people(self, result: DomainResult, company: str) -> None:
        """Find leaders the site does not name, then LinkedIn URLs that are still missing."""
        if not self._search:
            if any(not person.linkedin_url for person in result.key_leadership) or not result.key_leadership:
                result.warnings.append("Search skipped: no TAVILY_API_KEY, so leaders and LinkedIn URLs may be missing")
            return
        try:
            if self._llm and not any(_TOP_ROLE.search(person.role or "") for person in result.key_leadership):
                query = f"{company} ({result.domain}) founders CEO CTO"
                hits = await self._search.search(query, result.usage)
                pages = [CleanPage(hit.url, hit.title, f"{hit.title}\n{hit.content}") for hit in hits]
                found = await extract_people(
                    self._llm, company, pages, result.usage, self._settings.tokens_per_minute, "search"
                )
                result.key_leadership = merge_people(result.key_leadership, found)
            missing = [person for person in result.key_leadership if not person.linkedin_url]
            for person in missing[:_MAX_LINKEDIN_LOOKUPS]:
                query = f"{person.name} {company} LinkedIn"
                hits = await self._search.search(query, result.usage, domains=["linkedin.com/in"])
                person.linkedin_url = match_linkedin(person.name, company, hits)
                person.linkedin_source = "search" if person.linkedin_url else None
        except (SearchUnavailable, LLMUnavailable, RequestTooLarge) as error:
            result.warnings.append(f"Search incomplete: {error}")


def merge_people(known: list[Leader], found: list[Leader]) -> list[Leader]:
    """Fill gaps in `known` from `found`, then add new people."""
    merged = {fold(person.name): person for person in known}
    for person in found:
        current = merged.setdefault(fold(person.name), person)
        if current is not person:
            current.role = current.role or person.role
            if not current.linkedin_url:
                current.linkedin_url, current.linkedin_source = person.linkedin_url, person.linkedin_source
    return list(merged.values())[:10]


def save(results: Sequence[DomainResult], output: Path, model: str) -> None:
    """Write all results so far. The old file is replaced only once the new one is complete."""
    data = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "model": model,
        "total_estimated_cost_usd": round(sum(r.usage.estimated_cost_usd for r in results), 6),
        "results": [r.model_dump(mode="json") for r in results],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporary, output)
