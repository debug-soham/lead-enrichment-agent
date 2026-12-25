"""Domain clean-up, link normalising and link ranking."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit, urlunsplit

_DOMAIN = re.compile(r"^(?=.{4,253}$)([a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z][a-z0-9-]*[a-z0-9]$")
_FILE = re.compile(r"\.(png|jpe?g|gif|svg|webp|ico|pdf|zip|css|js|json|xml|txt|mp4|woff2?|dmg|exe)$", re.I)

# Word in the URL path or link text -> how useful the page is likely to be.
_USEFUL = {
    "leadership": 10, "team": 10, "founders": 10, "management": 10, "people": 9,
    "about": 9, "company": 8, "contact": 8, "sales": 6, "pricing": 6,
    "press": 5, "media": 5, "newsroom": 5, "privacy": 4, "legal": 4, "imprint": 5,
    "impressum": 5, "support": 4, "security": 3, "careers": 3, "jobs": 2, "customers": 2,
}  # fmt: skip
_LOCALE = re.compile(r"[a-z]{2}(-[a-z]{2})?")  # /jp/about and /pt-br/about repeat pages we can already read.
_NOISE = {
    "blog", "docs", "documentation", "login", "signin", "signup", "register", "changelog",
    "templates", "category", "integrations", "events", "webinars", "tutorials", "compare", "search",
    "solutions", "product", "products", "features", "modules", "case", "stories",
}  # fmt: skip

_GUESSES = {
    ("about", "company", "team", "leadership"): ("/about", "/company", "/team"),
    ("contact",): ("/contact",),
}


@dataclass(frozen=True)
class Link:
    url: str
    text: str
    score: int = 0


def normalize_domain(raw: str) -> str:
    """Turn 'https://www.Example.com/x' into 'example.com'. Raises ValueError if invalid."""
    value = raw.strip().lower()
    try:
        host = urlsplit(value if "://" in value else f"//{value}").hostname or ""
        host = host.rstrip(".").removeprefix("www.").encode("idna").decode()
    except (ValueError, UnicodeError):
        host = ""
    if not _DOMAIN.match(host):
        raise ValueError(f"not a valid domain: {raw!r}")
    return host


def same_site(url: str, domain: str) -> bool:
    host = urlsplit(url).hostname or ""
    return host == domain or host.endswith(f".{domain}")


def canonical_url(base: str, href: str) -> str | None:
    """Absolute URL without fragment, tracking query or trailing slash. None if not a web page."""
    try:
        parts = urlsplit(urljoin(base, href.strip()))
        if parts.scheme not in ("http", "https") or not parts.hostname or _FILE.search(parts.path):
            return None
        host = parts.hostname + (f":{parts.port}" if parts.port else "")
    except ValueError:
        return None
    # Keep only the page number, so paginated lists work and tracking links collapse.
    query = urlencode([(k, v) for k, v in parse_qsl(parts.query) if k == "page"])
    return urlunsplit((parts.scheme, host, parts.path.rstrip("/"), query, ""))


def page_key(url: str) -> str:
    """Identity of a page, ignoring scheme and 'www.'."""
    parts = urlsplit(url)
    query = urlencode([(k, v) for k, v in parse_qsl(parts.query) if k == "page"])
    return f"{parts.netloc.removeprefix('www.')}{parts.path.rstrip('/')}?{query}"


def score_link(url: str, text: str) -> int:
    parts = urlsplit(url)
    segments = [s for s in parts.path.lower().split("/") if s]
    path_words = {w for s in segments for w in re.split(r"[-_.]", s)}
    path_words |= set((parts.hostname or "").split(".")[:-2])
    text_words = set(re.findall(r"[a-z]+", text.lower())) if len(text.split()) <= 3 else set()
    if path_words & _NOISE or (segments and _LOCALE.fullmatch(segments[0])):
        return 0
    score = max((_USEFUL.get(w, 0) for w in path_words | text_words), default=0)
    if parts.query:  # Next page of a list we already care about.
        score = max(score, 1)
    return max(score - 2 * max(len(segments) - 2, 0), 0)


def rank_links(links: Iterable[tuple[str, str]], domain: str) -> list[Link]:
    """Unique same-site links, most promising first. Links that score 0 are dropped."""
    best: dict[str, Link] = {}
    for url, text in links:
        if not same_site(url, domain):
            continue
        link = Link(url, " ".join(text.split())[:60], score_link(url, text))
        key = page_key(url)
        if link.score > 0 and (key not in best or link.score > best[key].score):
            best[key] = link
    return sorted(best.values(), key=lambda link: (-link.score, len(link.url), link.url))


def guess_links(known: Iterable[Link], home_url: str) -> list[Link]:
    """Common addresses to try when the site links to no about or contact page."""
    words = {w for link in known for w in re.split(r"[^a-z]+", urlsplit(link.url).path.lower())}
    guesses = []
    for topic, paths in _GUESSES.items():
        if not words & set(topic):
            for path in paths:
                url = canonical_url(home_url, path)
                if url:
                    guesses.append(Link(url, "(guessed address, may not exist)", 1))
    return guesses
