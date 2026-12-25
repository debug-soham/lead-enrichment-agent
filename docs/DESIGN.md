# Design: Autonomous Lead Enrichment Agent

## Intent

Take a list of company domains, read each company's public website, and write
structured lead data to `output.json`. One bad site must never stop the run, and
nothing in the output may be invented by the model.

**Non-goals:** evading bot blockers, scraping LinkedIn itself, crawling whole sites.

## Constraints

- Groq free tier, `openai/gpt-oss-120b`: 8,000 tokens and 10 requests a minute,
  200,000 tokens and 100 requests a day. Every request (prompt plus output
  allowance) stays under the per-minute limit, and requests are paced.
- Strict JSON-schema mode: every field required, objects closed.
- Search is optional. Without a Tavily key the search step is skipped.

## Approaches considered

| Approach | Trade-off |
|---|---|
| **Custom decide/act/observe loop (chosen)** | Small, easy to explain and test; every step has a hard limit |
| LangGraph | Same loop with an extra framework to learn and maintain |
| Browser-Use | Very flexible, but many LLM calls per page; does not fit 8,000 tokens a minute |
| Fixed list of paths | Cheapest, but misses real pages (`postman.com/team` redirects to pricing) |

## Flow per domain

1. **Homepage** - load in headless Chromium. Try `https://`, `https://www.`, then `http://`.
2. **Agent loop** - up to 3 steps. The model sees what is still missing, the pages
   read so far and a ranked list of real links, then picks up to 3 links or finishes.
   If the model is unavailable, the ranking alone picks the pages.
3. **Clean** - drop scripts, styles, SVGs, menus, footers and repeated text. Emails,
   LinkedIn links and JSON-LD are collected before anything is dropped.
4. **Extract** - one call for overview, audience and contacts; one or two for people.
5. **Verify** - keep a person, email or LinkedIn URL only if it is in the evidence.
6. **Search** - find leaders the site does not name, then missing LinkedIn URLs.
   If the site is blocked, search results stand in for its pages.
7. **Score** - confidence is computed from which fields were found and from where.

## Modules

| File | Responsibility |
|---|---|
| `config.py` | Settings from `.env` |
| `models.py` | Pydantic models: LLM schemas and output |
| `urls.py` | Domain clean-up, link normalising and ranking |
| `browser.py` | Playwright session, retries, block detection |
| `cleaner.py` | HTML to compact text, emails, links |
| `llm.py` | Groq client: strict schemas, pacing, retries, cost |
| `prompts.py` | Prompt text |
| `navigator.py` | The agent loop |
| `extractor.py` | Prompt budgeting, extraction, evidence checks |
| `search.py` | Tavily lookups and LinkedIn matching |
| `scoring.py` | Confidence score |
| `pipeline.py` | One domain end to end, and the full run |
| `cli.py` | Command line and logging |

## Failure behaviour

| Problem | Result |
|---|---|
| 404 | Page recorded, crawl continues |
| Timeout, 5xx | Retried once with a delay, then recorded |
| 429 | Retried once after the wait the site asks for (capped), then recorded |
| Bot blocker | Recorded, not evaded; search results are used if available |
| Groq 429 | Wait as told; if the wait is over 90 seconds, treat the LLM as unavailable |
| LLM unavailable | Domain is `partial`: contacts and pages are still saved |
| Anything unexpected | Domain is `failed` with the error; the next domain still runs |
