"""Command line: python -m lead_agent postman.com supabase.com vapi.ai"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from playwright.async_api import Error as PlaywrightError

from .browser import Browser
from .config import Settings
from .llm import GroqLLM
from .models import DomainResult
from .pipeline import LeadPipeline
from .search import TavilySearch


def main(argv: Sequence[str] | None = None) -> int:
    """Exit code: 0 if every domain gave data, 1 if any failed, 2 if the run could not start."""
    parser = argparse.ArgumentParser(prog="lead_agent", description="Collect lead data from company websites.")
    parser.add_argument("domains", nargs="*", help="company domains, for example: postman.com supabase.com")
    parser.add_argument("-f", "--file", type=Path, help="text file with one domain per line (# starts a comment)")
    parser.add_argument("-o", "--output", type=Path, default=Path("output.json"), help="default: output.json")
    parser.add_argument("--no-llm", action="store_true", help="crawl only: contacts and pages, no Groq key needed")
    args = parser.parse_args(argv)

    for stream in (sys.stdout, sys.stderr):  # Windows consoles cannot print every name.
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    for noisy in ("httpx", "groq"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    try:
        domains = [*args.domains, *(_read_domains(args.file) if args.file else [])]
        settings = Settings.from_env()
    except (OSError, ValueError) as error:
        return _stop(str(error))
    if not domains:
        return _stop("give at least one domain, for example: python -m lead_agent postman.com")
    if not settings.groq_api_key and not args.no_llm:
        return _stop("GROQ_API_KEY is not set. Copy .env.example to .env and add your key, or use --no-llm")

    try:
        results = asyncio.run(_run(settings, domains, args.output, use_llm=not args.no_llm))
    except PlaywrightError as error:
        if "playwright install" in error.message:
            return _stop("Chromium is not installed. Run: python -m playwright install chromium")
        return _stop(f"the browser could not start: {error.message.splitlines()[0]}")
    except OSError as error:
        return _stop(f"could not write {args.output}: {error}")
    except KeyboardInterrupt:
        return _stop(f"interrupted. Finished domains are in {args.output}")
    _print_summary(results, args.output)
    return 1 if any(r.status == "failed" for r in results) else 0


async def _run(settings: Settings, domains: Sequence[str], output: Path, use_llm: bool) -> list[DomainResult]:
    llm = GroqLLM(settings) if use_llm else None
    search = TavilySearch(settings.tavily_api_key) if settings.tavily_api_key else None
    try:
        async with Browser(settings.nav_timeout_seconds) as browser:
            return await LeadPipeline(settings, browser, llm, search).run(domains, output)
    finally:
        if search:
            await search.close()


def _read_domains(path: Path) -> list[str]:
    lines = (line.partition("#")[0].strip() for line in path.read_text(encoding="utf-8-sig").splitlines())
    return [line for line in lines if line]


def _stop(message: str) -> int:
    print(f"Error: {message}", file=sys.stderr)
    return 2


def _print_summary(results: Sequence[DomainResult], output: Path) -> None:
    print(f"\n{'DOMAIN':<24}{'STATUS':<10}{'SCORE':>6}{'EMAILS':>8}{'PEOPLE':>8}{'TOKENS':>9}{'COST':>11}{'TIME':>8}")
    for r in results:
        tokens = r.usage.input_tokens + r.usage.output_tokens
        print(
            f"{r.domain[:23]:<24}{r.status:<10}{r.data_confidence_score:>6.2f}{len(r.contact_points):>8}"
            f"{len(r.key_leadership):>8}{tokens:>9}{r.usage.estimated_cost_usd:>10.4f}${r.duration_seconds:>7.0f}s"
        )
    print(f"\nTotal estimated cost: ${sum(r.usage.estimated_cost_usd for r in results):.4f}. Saved to {output}")
