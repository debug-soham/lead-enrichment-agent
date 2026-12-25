import asyncio

import pytest

from lead_agent.browser import Browser
from lead_agent.models import ErrorKind


@pytest.fixture
async def browser():
    async with Browser(timeout_seconds=1.5, retry_delay=0.05) as instance:
        yield instance


def url(site, path):
    return f"http://127.0.0.1:{site.server_port}{path}"


async def test_renders_javascript_and_load_more(browser, site):
    result = await browser.fetch(url(site, "/team"))
    assert result.error is None
    assert "Grace Hopper" in result.html and "Alan Turing" in result.html


@pytest.mark.parametrize(
    ("path", "error"),
    [
        ("/missing", ErrorKind.NOT_FOUND),
        ("/soft404", ErrorKind.NOT_FOUND),
        ("/blocked/contact", ErrorKind.BLOCKED),
        ("/challenge", ErrorKind.BLOCKED),
        ("/empty", ErrorKind.EMPTY),
        ("/private/x", ErrorKind.ROBOTS),
        ("/file", ErrorKind.NETWORK),
        ("/drop", ErrorKind.NETWORK),
        ("/hang", ErrorKind.TIMEOUT),
    ],
)
async def test_failures_are_reported_not_raised(browser, site, path, error):
    result = await browser.fetch(url(site, path))
    assert (result.error, result.html) == (error, None)
    assert result.detail


@pytest.mark.parametrize("path", ["/flaky", "/limited"])
async def test_temporary_errors_are_retried(browser, site, path):
    assert (await browser.fetch(url(site, path))).error is None


async def test_block_is_not_retried(browser, site):
    await browser.fetch(url(site, "/blocked/contact"))
    assert site.RequestHandlerClass.hits["/blocked/contact"] == 1


async def test_long_page_mentioning_access_denied_is_not_a_block(browser, site):
    assert (await browser.fetch(url(site, "/mentions"))).error is None


async def test_stuck_browser_cannot_hang_a_fetch(browser, site, monkeypatch):
    async def never(*args, **kwargs):
        await asyncio.sleep(3600)

    monkeypatch.setattr("lead_agent.browser._CLOSE_SECONDS", 0.1)
    monkeypatch.setattr("lead_agent.browser._RENDER_SECONDS", 0.1)
    monkeypatch.setattr("lead_agent.browser._settle", never)
    monkeypatch.setattr("playwright.async_api.Page.close", never)
    async with asyncio.timeout(10):
        assert (await browser.fetch(url(site, "/pricing"))).error is ErrorKind.TIMEOUT


async def test_unknown_host(browser):
    assert (await browser.fetch("http://nope.invalid")).error is ErrorKind.NETWORK


async def test_recovers_after_browser_crash(browser, site):
    await browser._browser.close()
    results = await asyncio.gather(*(browser.fetch(url(site, "/pricing")) for _ in range(3)))
    assert [r.error for r in results] == [None] * 3
