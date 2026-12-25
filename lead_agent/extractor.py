"""Builds small prompts from cleaned pages, and keeps only answers the evidence supports."""

from __future__ import annotations

import logging
import re
import unicodedata
from collections.abc import Iterable, Sequence

from . import prompts
from .cleaner import CleanPage, estimate_tokens, normalize_linkedin
from .llm import LLM, RequestTooLarge
from .models import ContactPoint, Leader, PeopleExtraction, ProfileExtraction, Source, Usage
from .urls import same_site

log = logging.getLogger(__name__)

_PROFILE_OUTPUT = 1200
_PEOPLE_OUTPUT = 1500
_PROMPT_OVERHEAD = 1300  # Instructions, schema and safety margin.
_PEOPLE_SIGNAL = re.compile(
    r"\b(co-?founders?|founders?|founded|c[etofimrp]o|chief|president|vp|vice president|head of|director|leadership)\b"
    r"|linkedin\.com/in/",
    re.I,
)
_PEOPLE_PAGE = re.compile(r"about|team|leader|company|people|founder|management", re.I)
_PROFILE_PAGE = re.compile(r"about|company|pricing|customers|product", re.I)
_LEGAL_PAGE = re.compile(r"privacy|legal|terms|security|policies", re.I)
_OUTSIDERS = re.compile(r"\b(investors?|backers|backed by|angels?|testimonials?|customers?|loved by|partners)\b", re.I)
_NAME_HEADING = re.compile(r"[^\W\d_a-z][\w'’.-]*( [\w'’.-]+){1,3}")
_QUOTE = re.compile(r"[\"“”„«].{30,}")
_PURPOSES = {
    "general": ("info", "hello", "contact", "hi", "team", "office"),
    "sales": ("sales", "business", "enterprise"),
    "support": ("support", "help", "success"),
    "press": ("press", "media", "pr"),
    "careers": ("careers", "jobs", "talent", "recruiting", "accommodations"),
    "legal": ("legal",),
    "privacy": ("privacy", "dpo", "gdpr"),
    "security": ("security", "abuse"),
}


def truncate(text: str, max_tokens: int) -> str:
    """Cut at a line break so that the estimate is at most `max_tokens`."""
    if estimate_tokens(text) <= max_tokens:
        return text
    return text[: max(max_tokens - 1, 0) * 7 // 2].rsplit("\n", 1)[0]


def _render(sections: Iterable[tuple[str, str]], max_tokens: int) -> str:
    """Join (url, text) sections in order until the budget is used."""
    parts: list[str] = []
    for url, text in sections:
        room = max_tokens - estimate_tokens("\n".join(parts)) - estimate_tokens(url) - 10
        if room < 60:
            break
        if text.strip():
            # The page must not be able to close the evidence block.
            body = truncate(text, room).replace("</evidence", "< /evidence")
            parts.append(f"## PAGE {url}\n{body}")
    return "\n".join(parts)


def _signal_lines(text: str) -> str:
    """Lines that mention leadership, with two lines of context either side."""
    lines = text.split("\n")
    keep = {j for i, line in enumerate(lines) if _PEOPLE_SIGNAL.search(line) for j in range(i - 2, i + 3)}
    return "\n".join(line[:600] for i, line in enumerate(lines) if i in keep)


def profile_evidence(pages: Sequence[CleanPage], max_tokens: int) -> str:
    """Homepage first, then about and pricing pages. No single page may fill the prompt."""
    others = [p for p in pages[1:] if not _LEGAL_PAGE.search(p.url)]
    ordered = [*pages[:1], *sorted(others, key=lambda p: not _PROFILE_PAGE.search(p.url))]
    return _render(((p.url, truncate(p.text, max_tokens * 2 // 5)) for p in ordered), max_tokens)


def people_evidence(pages: Sequence[CleanPage], max_tokens: int) -> str:
    """Whole about and team pages, but only the relevant lines of any other page."""
    main = [(p.url, truncate(p.text, max_tokens * 3 // 5)) for p in pages if _PEOPLE_PAGE.search(_path(p.url))]
    rest = [(p.url, _signal_lines(p.text)) for p in pages if not _PEOPLE_PAGE.search(_path(p.url))]
    return _render([*main, *rest], max_tokens)


def _path(url: str) -> str:
    return url.split("://", 1)[-1].partition("/")[2]


async def extract_profile(
    llm: LLM, domain: str, pages: Sequence[CleanPage], usage: Usage, tokens_per_minute: int
) -> ProfileExtraction:
    emails = list(dict.fromkeys(e for p in pages for e in p.emails))[:25]
    budget = min(tokens_per_minute - _PROFILE_OUTPUT - _PROMPT_OVERHEAD, 6000)

    def build(max_tokens: int) -> str:
        return (
            f"Company domain: {domain}\nEMAILS FOUND: {', '.join(emails) or 'none'}\n"
            f"<evidence>\n{profile_evidence(pages, max_tokens)}\n</evidence>"
        )

    try:
        return await llm.extract(prompts.PROFILE, build(budget), ProfileExtraction, usage, _PROFILE_OUTPUT)
    except RequestTooLarge:
        return await llm.extract(prompts.PROFILE, build(budget // 2), ProfileExtraction, usage, _PROFILE_OUTPUT)


async def extract_people(
    llm: LLM,
    company: str,
    pages: Sequence[CleanPage],
    usage: Usage,
    tokens_per_minute: int,
    source: Source = "website",
) -> list[Leader]:
    """Leaders named in `pages`. Makes no request when nothing mentions leadership."""
    budget = min(tokens_per_minute - _PEOPLE_OUTPUT - _PROMPT_OVERHEAD, 6000)
    evidence = people_evidence(pages, budget)
    if not _PEOPLE_SIGNAL.search(evidence):
        return []

    def build(text: str) -> str:
        return f"Company: {company}\n<evidence>\n{text}\n</evidence>"

    try:
        found = await llm.extract(prompts.PEOPLE, build(evidence), PeopleExtraction, usage, _PEOPLE_OUTPUT)
    except RequestTooLarge:
        evidence = people_evidence(pages, budget // 2)
        found = await llm.extract(prompts.PEOPLE, build(evidence), PeopleExtraction, usage, _PEOPLE_OUTPUT)
    return verify_people(found, evidence, source)


def fold(text: str) -> str:
    """Lower case, without accents or punctuation, for forgiving comparisons."""
    plain = unicodedata.normalize("NFKD", text)
    plain = "".join(c for c in plain if not unicodedata.combining(c)).casefold()
    return " ".join(re.sub(r"[^\w]+", " ", plain).split())


def verify_people(found: PeopleExtraction, evidence: str, source: Source) -> list[Leader]:
    """Drop people, roles and URLs that the evidence does not contain."""
    folded = f" {fold(evidence)} "
    profiles = {normalize_linkedin(u) for u in re.findall(r"https?://[^\s)\]\"'<>|]+", evidence)}
    leaders: dict[str, Leader] = {}
    for person in found.people:
        key = fold(person.name)
        if len(key.split()) < 2 or f" {key} " not in folded:
            log.info("  Dropped %r: not in the page text", person.name)
            continue
        if _only_among_outsiders(key, evidence):
            log.info("  Dropped %r: listed as an investor, or quoted as a customer", person.name)
            continue
        role = " ".join((person.role or "").split()) or None
        if role and not set(fold(role).split()) - {"and", "of", "the", "at"} <= set(folded.split()):
            role = None
        profile = normalize_linkedin(person.linkedin_url or "")
        profile = profile if profile in profiles else None
        leaders.setdefault(
            key,
            Leader(
                name=" ".join(person.name.split()),
                role=role,
                linkedin_url=profile,
                source=source,
                linkedin_source=source if profile else None,
            ),
        )
    return list(leaders.values())[:10]


def _only_among_outsiders(folded_name: str, evidence: str) -> bool:
    """True if every mention is under a heading such as 'Our investors', or signs a testimonial."""
    sections: list[bool] = []
    outsiders = False
    level = 0
    lines = evidence.split("\n")
    for i, line in enumerate(lines):
        heading = re.match(r"(#+) (.+)", line)
        if heading:
            depth, title = len(heading[1]), heading[2]
            # In an investor grid each name can be its own, deeper heading.
            person_in_grid = outsiders and depth > level and _NAME_HEADING.fullmatch(title)
            if not person_in_grid:
                outsiders = bool(_OUTSIDERS.search(title)) and not title.startswith("PAGE ")
                level = depth
        if f" {folded_name} " in f" {fold(line)} ":
            signs_quote = len(line) < 80 and any(_QUOTE.match(above) for above in lines[max(i - 2, 0) : i])
            sections.append(outsiders or signs_quote)
    return bool(sections) and all(sections)


def build_contacts(
    profile: ProfileExtraction | None, pages: Sequence[CleanPage], domains: Iterable[str]
) -> list[ContactPoint]:
    """Every company address found on the site, plus outside addresses the model vouches for."""
    domains = set(domains)
    purposes = {c.email.strip().lower(): c.purpose for c in profile.contacts} if profile else {}
    contacts: dict[str, ContactPoint] = {}
    for page in pages:
        for email in page.emails:
            own = any(same_site(f"https://{email.rpartition('@')[2]}", d) for d in domains)
            if email not in contacts and (own or email in purposes):
                name = email.partition("@")[0]
                obvious = next((p for p, names in _PURPOSES.items() if name in names), None)
                purpose = obvious or purposes.get(email) or guess_purpose(email)
                contacts[email] = ContactPoint(email=email, purpose=purpose, source_url=page.url)
    order = [*_PURPOSES, "other"]
    return sorted(contacts.values(), key=lambda c: order.index(c.purpose))


def guess_purpose(email: str) -> str:
    words = set(re.split(r"[.+_-]", email.partition("@")[0]))
    return next((purpose for purpose, names in _PURPOSES.items() if words & set(names)), "other")
