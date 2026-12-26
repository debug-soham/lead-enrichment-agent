import httpx
import pytest

from lead_agent.models import Usage
from lead_agent.search import SearchHit, SearchUnavailable, TavilySearch, match_linkedin

URL = "https://www.linkedin.com/in/"


async def no_wait(seconds):
    pass


def tavily(handler):
    return TavilySearch("key", httpx.AsyncClient(transport=httpx.MockTransport(handler)), no_wait)


async def test_search_parses_results_and_counts_usage():
    def handler(request):
        assert request.headers["authorization"] == "Bearer key"
        return httpx.Response(200, json={"results": [{"title": "T", "url": "https://x.com", "content": None}]})

    usage = Usage()
    assert await tavily(handler).search("q", usage) == [SearchHit("T", "https://x.com", "")]
    assert usage.search_requests == 1


@pytest.mark.parametrize(("status", "calls"), [(401, 1), (432, 1), (400, 6), (500, 6)])
async def test_errors_become_search_unavailable(status, calls):
    seen = []
    search = tavily(lambda request: seen.append(1) or httpx.Response(status))
    for _ in range(2):
        with pytest.raises(SearchUnavailable):
            await search.search("q", Usage())
    assert len(seen) == calls


@pytest.mark.parametrize("status", [400, 429, 503])
async def test_one_temporary_error_does_not_lose_the_search(status):
    answers = [httpx.Response(status, text="try later"), httpx.Response(200, json={"results": []})]
    usage = Usage()
    assert await tavily(lambda request: answers.pop(0)).search("q", usage) == []
    assert usage.search_requests == 1


@pytest.mark.parametrize("body", [b"not json", b"[]", b'{"results":[{"title":"no url"}]}', b'{"results":[null]}'])
async def test_malformed_answers_become_search_unavailable(body):
    with pytest.raises(SearchUnavailable):
        await tavily(lambda request: httpx.Response(200, content=body)).search("q", Usage())


def test_linkedin_match_needs_name_and_company():
    hits = [
        SearchHit("Acme | LinkedIn", "https://www.linkedin.com/company/acme", "Ada Byron"),
        SearchHit("Ada Smith - Acme", URL + "ada-smith", "Acme"),
        SearchHit("Ada Byron - Baker", URL + "ada-baker", "Acmeology"),
        SearchHit("Ada Byron - CEO at Acme", URL + "Ada-B/", ""),
    ]
    assert match_linkedin("Ada Byron", "Acme", hits) == URL + "ada-b"
    assert match_linkedin("Ada Byron", "Acme", hits[:3]) is None


def test_linkedin_match_when_the_title_is_only_an_address():
    other = SearchHit(URL + "jessica", URL + "jessica", "# Jessica Losquadro ## Activity - Ant Wilson , co-founder of Supabase")
    own = SearchHit(URL + "ant-wilson-46179937", URL + "ant-wilson-46179937", "# Ant Wilson\nHeadline: Co-Founder & CTO at Supabase")
    assert match_linkedin("Ant Wilson", "Supabase", [other, own]) == URL + "ant-wilson-46179937"
    assert match_linkedin("Ant Wilson", "Supabase", [other]) is None
