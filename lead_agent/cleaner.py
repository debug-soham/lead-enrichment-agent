"""Turn a rendered HTML page into compact text plus the facts worth keeping."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import unquote

from bs4 import BeautifulSoup, Comment, NavigableString, Tag

from .urls import canonical_url

_DROP = [
    "script", "style", "svg", "noscript", "template", "iframe", "canvas", "video", "audio",
    "picture", "img", "form", "nav", "footer", "dialog", "code", "pre",
]  # fmt: skip
_BLOCKS = [
    "p", "div", "section", "article", "li", "ul", "ol", "tr", "table", "br", "main", "header",
    "aside", "figure", "figcaption", "blockquote", "dl", "dt", "dd", "button",
    "h1", "h2", "h3", "h4", "h5", "h6",
]  # fmt: skip
_COOKIE_BANNER = re.compile(r"cookie-?(banner|consent|notice)|onetrust|consent-(banner|modal)", re.I)
_EMAIL = re.compile(r"(?<![\w.+%-])[a-z0-9][\w.+%-]*@(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+[a-z]{2,24}(?![\w-])", re.I)
_PLACEHOLDER = re.compile(
    r"^(you|your|name|user|username|email|john|jane|jane\.doe|john\.doe|foo|test|someone)@"
    r"|@(.+\.)?(example|email|domain|acme|yourcompany|company)\.[a-z]+$"
    r"|\.(png|jpe?g|gif|svg|webp|css|js)$",
    re.I,
)
_LINKEDIN_PERSON = re.compile(r"https?://(?:[a-z]{2,3}\.)?linkedin\.com/in/([^/?#\s\"')\]]+)", re.I)
_ORG_TYPES = {"organization", "corporation", "person", "localbusiness", "softwareapplication"}


@dataclass
class CleanPage:
    url: str
    title: str = ""
    text: str = ""
    emails: list[str] = field(default_factory=list)
    links: list[tuple[str, str]] = field(default_factory=list)


def estimate_tokens(text: str) -> int:
    """Rough and slightly high on purpose, so prompts stay under the rate limit."""
    return len(text) * 10 // 35 + 1


def normalize_linkedin(url: str) -> str | None:
    """Canonical personal profile URL, or None if it is not one."""
    match = _LINKEDIN_PERSON.match(url.strip())
    return f"https://www.linkedin.com/in/{unquote(match[1]).lower()}" if match else None


def find_emails(text: str) -> list[str]:
    found = (m.group().lower().rstrip(".") for m in _EMAIL.finditer(text))
    return list(dict.fromkeys(e for e in found if not _PLACEHOLDER.search(e)))


def clean_page(html: str, url: str, seen_lines: set[str] | None = None) -> CleanPage:
    """Extract text, emails and links.

    `seen_lines` is shared between pages of one site: long lines already seen on
    another page (banners, testimonials) are dropped.
    """
    soup = BeautifulSoup(html, "lxml")
    title = " ".join(soup.title.get_text().split()) if soup.title else ""
    description = _meta(soup, "description") or _meta(soup, "og:description")

    # Collect facts first: menus and footers hold most links and emails.
    links = _links(soup, url)
    facts = list(_json_ld_facts(soup))
    emails = _mailto(soup) + _cloudflare_emails(soup)

    for node in soup(["script", "style", "noscript", "template", "code", "pre"]):
        node.decompose()
    emails += find_emails(soup.get_text(" ")) + find_emails(" ".join(facts))

    _strip_boilerplate(soup)
    _mark_structure(soup)
    lines = [f"Description: {description}"] if description else []
    lines += facts
    lines += (" ".join(line.split()) for line in soup.get_text(" ").split("\n"))
    text = "\n".join(_unique_lines(lines, seen_lines if seen_lines is not None else set()))
    return CleanPage(url=url, title=title, text=text, emails=list(dict.fromkeys(emails)), links=links)


def _meta(soup: BeautifulSoup, name: str) -> str:
    tag = soup.find("meta", attrs={"name": name}) or soup.find("meta", attrs={"property": name})
    return " ".join(str(tag.get("content") or "").split()) if tag else ""


def _links(soup: BeautifulSoup, base: str) -> list[tuple[str, str]]:
    found = []
    for a in soup.find_all(["a", "link"], href=True):
        if a.name == "link" and "next" not in (a.get("rel") or []):
            continue
        target = canonical_url(base, str(a["href"]))
        if target:
            found.append((target, a.get_text(" ", strip=True) or str(a.get("aria-label") or "")))
    return found


def _mailto(soup: BeautifulSoup) -> list[str]:
    hrefs = (str(a["href"]) for a in soup.find_all("a", href=re.compile(r"^mailto:", re.I)))
    return [e for href in hrefs for e in find_emails(unquote(href[7:].split("?")[0]))]


def _cloudflare_emails(soup: BeautifulSoup) -> list[str]:
    """Decode addresses that Cloudflare writes as hex for its own script to restore."""
    found: list[str] = []
    for tag in soup.find_all(attrs={"data-cfemail": True}):
        try:
            raw = bytes.fromhex(str(tag["data-cfemail"]))
            decoded = bytes(b ^ raw[0] for b in raw[1:]).decode()
        except (ValueError, IndexError):
            continue
        tag.string = decoded
        found += find_emails(decoded)
    return found


def _json_ld_facts(soup: BeautifulSoup) -> Iterator[str]:
    """Organization and Person entries that sites publish for search engines."""
    for script in soup.find_all("script", type="application/ld+json"):
        try:
            data = json.loads(script.get_text())
        except ValueError:
            continue
        for item in _walk(data):
            kinds = item.get("@type")
            kinds = kinds if isinstance(kinds, list) else [kinds]
            if not {str(k).lower() for k in kinds} & _ORG_TYPES or not isinstance(item.get("name"), str):
                continue
            facts = [f"{kinds[0]}: {item['name']}"]
            for key in ("jobTitle", "email", "description"):
                if isinstance(item.get(key), str):
                    facts.append(f"{key}: {item[key]}")
            founders = item.get("founder") or item.get("founders") or []
            founders = founders if isinstance(founders, list) else [founders]
            names = [f.get("name") if isinstance(f, dict) else f for f in founders]
            names = [n for n in names if isinstance(n, str)]
            if names:
                facts.append(f"founders: {', '.join(names)}")
            same_as = item.get("sameAs") or []
            for link in same_as if isinstance(same_as, list) else [same_as]:
                if isinstance(link, str) and normalize_linkedin(link):
                    facts.append(link)
            if len(facts) > 1:
                yield " | ".join(" ".join(f.split()) for f in facts)


def _walk(data: Any) -> Iterator[dict[str, Any]]:
    if isinstance(data, dict):
        yield data
        data = list(data.values())
    if isinstance(data, list):
        for value in data:
            yield from _walk(value)


def _strip_boilerplate(soup: BeautifulSoup) -> None:
    for node in soup(_DROP):
        if not node.decomposed:
            node.decompose()
    for node in soup.find_all(string=lambda s: isinstance(s, Comment)):
        node.extract()
    for header in soup.find_all("header"):
        if not header.decomposed and not header.find_parent(["main", "article", "section"]):
            header.decompose()
    for node in soup.find_all(["div", "section", "aside"]):
        if node.decomposed:
            continue
        label = f"{node.get('id') or ''} {' '.join(node.get('class') or [])}"
        if _COOKIE_BANNER.search(label):
            node.decompose()


def _mark_structure(soup: BeautifulSoup) -> None:
    """Add line breaks, heading marks and LinkedIn URLs so plain text keeps its meaning."""
    for a in soup.find_all("a", href=True):
        profile = normalize_linkedin(str(a["href"]))
        if profile:
            a.append(NavigableString(f" ({profile}) "))
    for quote in soup.find_all(["blockquote", "q"]):
        # Keep the fact that this is a quotation, so its author is not taken for staff.
        first = next((text for text in quote.find_all(string=True) if text.strip()), None)
        if first and not first.strip().startswith(('"', "“")):
            first.replace_with(f"“{first.lstrip()}")
    for tag in soup.find_all(_BLOCKS):
        if isinstance(tag, Tag):
            mark = "#" * int(tag.name[1]) + " " if re.fullmatch(r"h[1-6]", tag.name) else ""
            tag.insert(0, NavigableString(f"\n{mark}"))
            tag.append(NavigableString("\n"))


def _unique_lines(lines: list[str], seen: set[str]) -> Iterator[str]:
    """Drop empty lines and repeated long ones. Short lines repeat for good reason ('Engineer')."""
    previous = ""
    for line in lines:
        if not re.search(r"\w", line) or line == previous:
            continue
        previous = line
        if len(line) > 40:
            if line in seen:
                continue
            seen.add(line)
        yield line
