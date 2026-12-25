"""Pydantic models: what the LLM must return, and what we write to disk."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Source = Literal["website", "search"]


# --- What the LLM must return -------------------------------------------------
# Groq's strict mode needs every field to be required and every object closed,
# so these models have no defaults and forbid extra fields.


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class NextAction(StrictModel):
    """The agent's decision at each navigation step."""

    reason: str = Field(description="One short sentence explaining the choice")
    action: Literal["open_pages", "finish"]
    link_ids: list[int] = Field(description="Up to 3 link ids to open; empty when finishing")


class ExtractedContact(StrictModel):
    email: str = Field(description="Copied exactly from the EMAILS FOUND list")
    purpose: Literal["general", "sales", "support", "press", "careers", "legal", "privacy", "security", "other"]


class ProfileExtraction(StrictModel):
    company_name: str
    overview_sentence_1: str = Field(description="One sentence: what the company makes or does")
    overview_sentence_2: str = Field(description="One sentence: its main capabilities or how it is used")
    target_audience: str | None = Field(description="Who the product is built for; null if the text does not say")
    contacts: list[ExtractedContact]


class ExtractedPerson(StrictModel):
    name: str = Field(description="Full name exactly as written")
    role: str | None = Field(description="Role at this company as written; null if not stated")
    linkedin_url: str | None = Field(description="linkedin.com/in/ URL shown next to this person, else null")


class PeopleExtraction(StrictModel):
    people: list[ExtractedPerson]


# --- What we write to output.json ---------------------------------------------


class ErrorKind(StrEnum):
    NOT_FOUND = "not_found"
    BLOCKED = "blocked"
    TIMEOUT = "timeout"
    HTTP_ERROR = "http_error"
    NETWORK = "network"
    EMPTY = "empty"
    ROBOTS = "disallowed_by_robots"


class ContactPoint(BaseModel):
    email: str
    purpose: str
    source_url: str


class Leader(BaseModel):
    name: str
    role: str | None = None
    linkedin_url: str | None = None
    source: Source = "website"
    linkedin_source: Source | None = None


class PageRecord(BaseModel):
    url: str
    title: str = ""
    tokens: int = 0
    error: ErrorKind | None = None
    detail: str | None = None


class Usage(BaseModel):
    llm_requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    search_requests: int = 0


class DomainResult(BaseModel):
    domain: str
    status: Literal["success", "partial", "failed"] = "failed"
    company_name: str | None = None
    company_overview: str | None = None
    target_audience: str | None = None
    contact_points: list[ContactPoint] = Field(default_factory=list)
    key_leadership: list[Leader] = Field(default_factory=list)
    data_confidence_score: float = 0.0
    confidence_breakdown: dict[str, float] = Field(default_factory=dict)
    pages: list[PageRecord] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    duration_seconds: float = 0.0
