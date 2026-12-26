"""The whole pipeline with real Chromium and a local site. Only Groq and Tavily are replaced."""

import json

import pytest

from lead_agent.browser import Browser, FetchResult
from lead_agent.cli import main
from lead_agent.config import Settings
from lead_agent.llm import LLMUnavailable
from lead_agent.models import (
    ErrorKind, ExtractedContact, ExtractedPerson, NextAction, PeopleExtraction, ProfileExtraction,
)  # fmt: skip
from lead_agent.pipeline import LeadPipeline
from lead_agent.search import SearchHit


class FakeLLM:
    def __init__(self, people=(("Grace Hopper", "CEO"),)):
        self.people = people
        self.prompts = []

    async def extract(self, system, user, schema, usage, max_output=0):
        self.prompts.append(user)
        if schema is NextAction:
            action = "open_pages" if len(self.prompts) == 1 else "finish"
            return NextAction(reason="test", action=action, link_ids=[0, 1, 2, 99, -1])
        if schema is ProfileExtraction:
            return ProfileExtraction(
                company_name="Rockets", overview_sentence_1="Builds rockets.", overview_sentence_2="Sells them",
                target_audience="Astronauts", contacts=[ExtractedContact(email="hello@rockets.test", purpose="general")],
            )  # fmt: skip
        return PeopleExtraction(people=[ExtractedPerson(name=n, role=r, linkedin_url=None) for n, r in self.people])


class DownLLM:
    async def extract(self, *args, **kwargs):
        raise LLMUnavailable("limit reached")


class FakeSearch:
    async def search(self, query, usage, domains=(), limit=5):
        return [
            SearchHit(
                "Grace Hopper - CEO at Rockets", "https://www.linkedin.com/in/ghopper",
                "Grace Hopper is founder and CEO of Rockets. Write to hello@rockets.test",
            ),
            SearchHit("Rockets", "https://rockets.test/about", "Founder and CEO Grace Hopper. hello@rockets.test"),
        ]  # fmt: skip


@pytest.fixture
async def browser(site):
    # Port 443 on the test server is not TLS, so this also covers falling back to http://.
    rule = f"--host-resolver-rules=MAP *.test 127.0.0.1:{site.server_port}"
    async with Browser(3, [rule], retry_delay=0) as instance:
        yield instance


async def test_full_run_survives_bad_domains_and_saves_each_one(browser, tmp_path):
    output = tmp_path / "new" / "output.json"
    pipeline = LeadPipeline(Settings(), browser, FakeLLM(), None)
    await pipeline.run(["nope.invalid", "not a domain", "rockets.test", "www.rockets.test"], output)
    results = json.loads(output.read_text(encoding="utf-8"))["results"]
    assert [(r["domain"], r["status"]) for r in results] == [
        ("nope.invalid", "failed"), ("not a domain", "failed"), ("rockets.test", "success"),
    ]  # fmt: skip
    good = results[2]
    assert good["company_overview"] == "Builds rockets. Sells them."
    assert good["contact_points"][0]["email"] == "hello@rockets.test"
    assert good["key_leadership"][0]["name"] == "Grace Hopper"
    assert 0 < good["data_confidence_score"] <= 1
    assert {"blocked", None} <= {p["error"] for p in good["pages"]}
    assert not output.with_name("output.json.tmp").exists()


async def test_llm_outage_still_saves_contacts(browser):
    result = await LeadPipeline(Settings(), browser, DownLLM(), None).enrich("rockets.test")
    assert result.status == "partial"
    assert result.contact_points[0].email == "hello@rockets.test"
    assert len(result.pages) > 1 and result.warnings


async def test_missing_linkedin_comes_from_search(browser):
    result = await LeadPipeline(Settings(), browser, FakeLLM(), FakeSearch()).enrich("rockets.test")
    person = result.key_leadership[0]
    assert (person.source, person.linkedin_source) == ("website", "search")
    assert person.linkedin_url.endswith("/ghopper")


class StubFetcher:
    def __init__(self, result):
        self.result = result
        self.calls = 0

    async def fetch(self, url):
        self.calls += 1
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


async def test_blocked_site_uses_search_and_scores_lower():
    blocked = StubFetcher(FetchResult("https://rockets.test", error=ErrorKind.BLOCKED, detail="HTTP 403"))
    result = await LeadPipeline(Settings(), blocked, FakeLLM(), FakeSearch()).enrich("rockets.test")
    assert blocked.calls == 1
    assert result.status == "success" and result.key_leadership[0].source == "search"
    assert result.data_confidence_score <= 0.6 and "HTTP 403" in result.warnings[0]


async def test_unexpected_error_is_contained():
    result = await LeadPipeline(Settings(), StubFetcher(RuntimeError("boom")), None, None).enrich("a.com")
    assert result.status == "failed" and "boom" in result.warnings[0]


async def test_redirect_to_another_domain_is_followed():
    html = "<title>N</title><a href='https://new.io/team'>Team</a><p>Write to hi@new.io or hi@old.io today</p>"
    result = await LeadPipeline(Settings(), StubFetcher(FetchResult("https://new.io", html)), None, None).enrich("old.io")
    assert [c.email for c in result.contact_points] == ["hi@new.io", "hi@old.io"]
    assert "old.io redirects to new.io" in result.warnings


def test_cli_reports_setup_problems(monkeypatch, capsys, tmp_path):
    for name in ("GROQ_API_KEY", "TAVILY_API_KEY"):
        monkeypatch.setenv(name, "")
    assert main([]) == 2
    assert main(["a.com"]) == 2
    assert main(["--file", str(tmp_path / "missing.txt")]) == 2
    monkeypatch.setenv("MAX_PAGES", "lots")
    assert main(["a.com", "--no-llm"]) == 2
    assert "MAX_PAGES must be a number" in capsys.readouterr().err


async def test_founders_are_searched_when_only_a_junior_leader_is_known(browser):
    class TwoStage(FakeLLM):
        async def extract(self, system, user, schema, usage, max_output=0):
            if schema is PeopleExtraction:
                self.people = [("Alan Turing", "CTO")] if "Alan Turing" in user else [("Grace Hopper", "CEO")]
            return await super().extract(system, user, schema, usage, max_output)

    result = await LeadPipeline(Settings(), browser, TwoStage(), FakeSearch()).enrich("rockets.test")
    assert [(p.name, p.source) for p in result.key_leadership] == [("Alan Turing", "website"), ("Grace Hopper", "search")]
