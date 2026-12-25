"""Groq client: strict JSON output, pacing for the per-minute limits, retries and cost."""

from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from collections.abc import Awaitable, Callable
from typing import Any, Protocol, TypeVar

import groq
from pydantic import BaseModel, ValidationError

from .cleaner import estimate_tokens
from .config import Settings
from .models import Usage

log = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)
_MAX_ATTEMPTS = 4
_LONGEST_WAIT_SECONDS = 90.0


class LLMUnavailable(Exception):
    """The model cannot answer now (bad key, daily limit, outage). Callers should fall back."""


class RequestTooLarge(Exception):
    """The prompt does not fit the limits. Callers should send less text."""


class LLM(Protocol):
    async def extract(self, system: str, user: str, schema: type[T], usage: Usage, max_output: int = 1500) -> T: ...


class RatePacer:
    """Waits until a request fits in the last 60 seconds of token and request limits."""

    def __init__(
        self,
        tokens_per_minute: int,
        requests_per_minute: int,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._token_limit = tokens_per_minute
        self._request_limit = requests_per_minute
        self._clock = clock
        self._sleep = sleep
        self._recent: deque[list[float]] = deque()  # [time, tokens]

    async def reserve(self, tokens: int) -> list[float]:
        """Wait for room, then book `tokens`. Set entry[1] to the real usage afterwards."""
        if tokens > self._token_limit:
            raise RequestTooLarge(f"{tokens} tokens does not fit {self._token_limit} per minute")
        while True:
            now = self._clock()
            while self._recent and now - self._recent[0][0] >= 60:
                self._recent.popleft()
            used = sum(entry[1] for entry in self._recent)
            if used + tokens <= self._token_limit and len(self._recent) < self._request_limit:
                entry = [now, float(tokens)]
                self._recent.append(entry)
                return entry
            wait = 60 - (now - self._recent[0][0]) + 0.1
            log.info("  Waiting %.0fs for the Groq per-minute limit", wait)
            await self._sleep(wait)


def strict_schema(model: type[BaseModel]) -> dict[str, Any]:
    """JSON schema for strict mode. Titles are removed because they only cost tokens."""

    def strip(node: Any, inside_properties: bool = False) -> Any:
        if isinstance(node, dict):
            return {
                key: strip(value, key in ("properties", "$defs"))
                for key, value in node.items()
                if inside_properties or key != "title"
            }
        return [strip(value) for value in node] if isinstance(node, list) else node

    return strip(model.model_json_schema())


class GroqLLM:
    def __init__(
        self,
        settings: Settings,
        client: Any | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._settings = settings
        self._client = client or groq.AsyncGroq(api_key=settings.groq_api_key, max_retries=0, timeout=60)
        self._sleep = sleep
        self._pacer = RatePacer(settings.tokens_per_minute, settings.requests_per_minute, sleep=sleep)
        self._down_reason: str | None = None

    async def extract(self, system: str, user: str, schema: type[T], usage: Usage, max_output: int = 1500) -> T:
        """Ask for one `schema` object. Raises LLMUnavailable or RequestTooLarge."""
        if self._down_reason:
            raise LLMUnavailable(self._down_reason)
        json_schema = strict_schema(schema)
        prompt_tokens = estimate_tokens(system + user + str(json_schema)) + 100
        problem = "no answer"
        for attempt in range(_MAX_ATTEMPTS):
            entry = await self._pacer.reserve(prompt_tokens + max_output)
            try:
                response = await self._client.chat.completions.create(
                    model=self._settings.model,
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                    response_format={
                        "type": "json_schema",
                        "json_schema": {"name": schema.__name__, "strict": True, "schema": json_schema},
                    },
                    max_completion_tokens=max_output,
                    reasoning_effort="low",
                    include_reasoning=False,
                    temperature=0,
                )
            except groq.RateLimitError as error:
                entry[1] = 0
                wait = _retry_after(error, default=20.0)
                if wait > _LONGEST_WAIT_SECONDS:
                    self._down_reason = f"Groq limit reached, resets in {wait / 60:.0f} min"
                    raise LLMUnavailable(self._down_reason) from error
                problem = "Groq rate limit"
                log.info("  Groq asked us to wait %.0fs", wait)
                await self._sleep(wait)
                continue
            except (groq.APIConnectionError, groq.InternalServerError) as error:
                entry[1] = 0
                problem = f"Groq is not responding ({type(error).__name__})"
                await self._sleep(2.0 * 2**attempt)
                continue
            except groq.BadRequestError as error:
                entry[1] = 0
                problem = f"Groq rejected the request: {_message(error)}"
                if attempt:
                    break
                # Groq also reports cut-off JSON this way, so retry once with more room.
                max_output = self._more_room(max_output, prompt_tokens)
                continue
            except groq.APIStatusError as error:
                entry[1] = 0
                if error.status_code == 413:
                    raise RequestTooLarge(_message(error)) from error
                self._down_reason = f"Groq error {error.status_code}: {_message(error)}"
                raise LLMUnavailable(self._down_reason) from error

            entry[1] = self._record(response, usage, fallback=prompt_tokens + max_output)
            try:
                return schema.model_validate_json(response.choices[0].message.content or "")
            except ValidationError:
                # Usually cut off: reasoning used up the allowance. Give it more room if it fits.
                problem = "Groq returned incomplete JSON"
                max_output = self._more_room(max_output, prompt_tokens)
        raise LLMUnavailable(problem)

    def _more_room(self, max_output: int, prompt_tokens: int) -> int:
        return max(min(int(max_output * 1.5), self._settings.tokens_per_minute - prompt_tokens), max_output)

    def _record(self, response: Any, usage: Usage, fallback: int) -> int:
        usage.llm_requests += 1
        if response.usage is None:
            return fallback
        prompt, completion = response.usage.prompt_tokens, response.usage.completion_tokens
        usage.input_tokens += prompt
        usage.output_tokens += completion
        cost = prompt * self._settings.price_input_per_mtok + completion * self._settings.price_output_per_mtok
        usage.estimated_cost_usd = round(usage.estimated_cost_usd + cost / 1_000_000, 6)
        return prompt + completion


def _retry_after(error: groq.APIStatusError, default: float) -> float:
    try:
        return max(float(error.response.headers.get("retry-after", default)), 1.0)
    except ValueError:
        return default


def _message(error: groq.APIStatusError) -> str:
    body = error.body
    detail = body.get("error") if isinstance(body, dict) else None
    text = detail.get("message") if isinstance(detail, dict) else None
    return " ".join(str(text or error.message).split())[:200]
