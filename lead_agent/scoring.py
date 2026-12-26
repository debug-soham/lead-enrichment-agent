"""Confidence score computed from what was found and where, not guessed by the model."""

from __future__ import annotations

from .models import DomainResult

_SEARCH_WEIGHT = 0.8  # A search result is weaker evidence than the company's own site.
_REACHABLE = {"general", "sales", "support", "press"}


def score(result: DomainResult, website_read: bool) -> tuple[float, dict[str, float]]:
    """Return (total between 0 and 1, points per field). Weights add up to 1."""
    people = result.key_leadership

    def share(weights: list[float]) -> float:
        return sum(weights) / len(people) if people else 0.0

    def trust(source: str | None) -> float:
        return 1.0 if source == "website" else _SEARCH_WEIGHT if source == "search" else 0.0

    points = {
        "overview": 0.25 if result.company_overview else 0.0,
        "target_audience": 0.15 if result.target_audience else 0.0,
        "contacts": 0.0,
        "leadership": 0.15 * share([trust(p.source) for p in people])
        + 0.10 * share([trust(p.source) if p.role else 0.0 for p in people]),
        "linkedin": 0.15 * share([trust(p.linkedin_source) for p in people]),
    }
    if result.contact_points:
        points["contacts"] = 0.20 if any(c.purpose in _REACHABLE for c in result.contact_points) else 0.10
    if not website_read:
        points = {name: value * 0.6 for name, value in points.items()}
    points = {name: round(value, 3) for name, value in points.items()}
    return round(min(sum(points.values()), 1.0), 2), points
