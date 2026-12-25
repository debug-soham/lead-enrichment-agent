from types import SimpleNamespace

import groq
import httpx
import pytest

from lead_agent.config import Settings
from lead_agent.llm import GroqLLM, LLMUnavailable, RatePacer, RequestTooLarge, strict_schema
from lead_agent.models import NextAction, PeopleExtraction, ProfileExtraction, Usage

GOOD = '{"reason":"r","action":"finish","link_ids":[]}'


def answer(content, prompt=100, completion=20):
    usage = SimpleNamespace(prompt_tokens=prompt, completion_tokens=completion)
    return SimpleNamespace(usage=usage, choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


def failure(kind, status, headers=None, message="nope"):
    response = httpx.Response(status, headers=headers, request=httpx.Request("POST", "https://groq.test"))
    return kind(message, response=response, body={"error": {"message": message}})


def make(*outcomes):
    calls, waits, queue = [], [], list(outcomes)

    async def create(**kwargs):
        calls.append(kwargs)
        outcome = queue.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    async def sleep(seconds):
        waits.append(seconds)

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    return GroqLLM(Settings(groq_api_key="x"), client, sleep), calls, waits


async def ask(llm, usage=None, max_output=500):
    return await llm.extract("system", "user", NextAction, usage or Usage(), max_output)


@pytest.mark.parametrize("model", [NextAction, ProfileExtraction, PeopleExtraction])
def test_schemas_follow_strict_mode_rules(model):
    def check(node):
        if isinstance(node, dict):
            if node.get("type") == "object":
                assert node["additionalProperties"] is False
                assert set(node["required"]) == set(node["properties"])
            assert "default" not in node
            for value in node.values():
                check(value)
        elif isinstance(node, list):
            for value in node:
                check(value)

    check(strict_schema(model))


async def test_success_records_tokens_and_cost():
    llm, calls, _ = make(answer(GOOD, 1_000, 200))
    usage = Usage()
    assert (await ask(llm, usage)).action == "finish"
    assert (usage.llm_requests, usage.input_tokens, usage.output_tokens) == (1, 1000, 200)
    assert usage.estimated_cost_usd == pytest.approx((1000 * 0.33 + 200 * 0.71) / 1e6)
    assert calls[0]["response_format"]["json_schema"]["strict"] is True


async def test_rate_limit_waits_as_told_then_succeeds():
    llm, _, waits = make(failure(groq.RateLimitError, 429, {"retry-after": "7"}), answer(GOOD))
    assert (await ask(llm)).action == "finish"
    assert waits == [7.0]


async def test_daily_limit_gives_up_and_later_calls_fail_fast():
    llm, calls, waits = make(failure(groq.RateLimitError, 429, {"retry-after": "3600"}))
    for _ in range(2):
        with pytest.raises(LLMUnavailable, match="60 min"):
            await ask(llm)
    assert len(calls) == 1 and waits == []


async def test_bad_key_is_not_retried():
    llm, calls, _ = make(failure(groq.AuthenticationError, 401, message="Invalid API Key"))
    with pytest.raises(LLMUnavailable, match="Invalid API Key"):
        await ask(llm)
    assert len(calls) == 1


async def test_cut_off_json_is_retried_with_more_room():
    llm, calls, _ = make(answer('{"reason":"r'), failure(groq.BadRequestError, 400), answer(GOOD))
    with pytest.raises(LLMUnavailable, match="rejected"):
        await ask(llm)
    assert [c["max_completion_tokens"] for c in calls] == [500, 750]


async def test_outage_is_retried_then_reported():
    error = groq.APIConnectionError(request=httpx.Request("POST", "https://groq.test"))
    llm, calls, waits = make(*[error] * 4)
    with pytest.raises(LLMUnavailable, match="not responding"):
        await ask(llm)
    assert len(calls) == 4 and waits == [2, 4, 8, 16]


async def test_too_large_is_reported_for_the_caller_to_shrink():
    llm, _, _ = make(failure(groq.APIStatusError, 413))
    with pytest.raises(RequestTooLarge):
        await ask(llm)
    with pytest.raises(RequestTooLarge):
        await ask(llm, max_output=9000)


async def test_pacer_keeps_each_minute_under_both_limits():
    now, log = [0.0], []

    async def sleep(seconds):
        now[0] += seconds

    pacer = RatePacer(8000, 3, clock=lambda: now[0], sleep=sleep)
    for tokens in (5000, 2500, 5000, 100, 100, 100):
        await pacer.reserve(tokens)
        log.append((now[0], tokens))
    for start, _ in log:
        window = [t for at, t in log if start <= at < start + 60]
        assert sum(window) <= 8000 and len(window) <= 3
