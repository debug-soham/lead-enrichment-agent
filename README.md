# Lead Enrichment Agent

Give it company domains. It reads each company's public website in a headless browser
and writes structured lead data to `output.json`: overview, target audience, contact
emails, leadership with LinkedIn URLs, and a confidence score.

## Setup

You need Python 3.11 or newer.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS or Linux

pip install -r requirements.txt
python -m playwright install chromium
```

Copy `.env.example` to `.env` and fill in the keys:

| Variable | Needed | Where to get it |
|---|---|---|
| `GROQ_API_KEY` | Yes | https://console.groq.com/keys (free) |
| `TAVILY_API_KEY` | No | https://app.tavily.com (free). Finds leaders and LinkedIn URLs that a site does not list |

The other settings in `.env.example` are optional.

## Run

```bash
python -m lead_agent postman.com supabase.com vapi.ai
```

| Option | Meaning |
|---|---|
| `-f domains.txt` | Read domains from a file, one per line |
| `-o leads.json` | Write somewhere other than `output.json` |
| `--no-llm` | Crawl only: emails and pages, no Groq key needed |

A run takes a few minutes, because requests are paced to stay inside Groq's free limit.

Exit codes: `0` every domain gave data, `1` at least one failed, `2` the run could not start.

## How it works

```
domain -> homepage -> [ choose links -> open pages -> repeat ] -> extract -> verify -> search -> score -> output.json
```

1. **Browse** (`browser.py`, `navigator.py`): Playwright renders the homepage. The model
   then chooses which real links to open next, up to 3 at a time for up to 3 steps. It
   sees what has been found so far and can stop early.
2. **Clean** (`cleaner.py`): scripts, styles, SVGs, menus, footers and repeated text are
   removed. Emails, LinkedIn links and JSON-LD facts are collected first. On the three
   test sites this turns homepages of 125,000 to 1,300,000 estimated tokens into 1,000 to 3,400.
3. **Extract** (`extractor.py`, `llm.py`): `openai/gpt-oss-120b` on Groq fills Pydantic
   schemas in strict JSON-schema mode.
4. **Verify** (`extractor.py`): names, roles, emails and LinkedIn URLs are kept only if they
   appear in the page text or search results. People listed under headings such as
   "Our investors", or signing a customer quote, are dropped.
5. **Search** (`search.py`): Tavily fills in missing leaders and LinkedIn URLs. A profile is
   accepted only if it matches the full name and mentions the company.
6. **Score** (`scoring.py`): see below.

[docs/DESIGN.md](docs/DESIGN.md) explains the choices and the alternatives.

## Output

Each result has these main fields:

| Field | Meaning |
|---|---|
| `status` | `success`: overview plus contacts or people. `partial`: some data. `failed`: none |
| `company_overview`, `target_audience` | Written by the model from the page text |
| `contact_points` | Email, purpose and the page it was found on |
| `key_leadership` | Name, role, LinkedIn URL, and whether each came from the `website` or `search` |
| `data_confidence_score` | 0.0 to 1.0, with the points in `confidence_breakdown` |
| `pages` | Every page tried, with its error if it failed |
| `usage` | Tokens, requests and estimated cost at Groq's paid price (the free tier costs nothing) |
| `warnings` | Anything skipped or limited |

**Confidence** is calculated, not guessed by the model: overview 0.25, audience 0.15,
contacts 0.20, leadership 0.25 and LinkedIn 0.15. Data from search counts for 80%.
If the website could not be read at all, the total is cut to 60%.

## When things go wrong

| Problem | What happens |
|---|---|
| 404 or missing page | Recorded; the crawl continues |
| Timeout, server error, 429 | Retried once, then recorded |
| Bot blocker or robots.txt rule | Respected and recorded; search results are used instead if available |
| Temporary search error | Tried up to 3 times, then noted in `warnings`; the run continues |
| Groq rate limit | Waits as long as Groq asks. At the daily limit, saves emails and pages without the model |
| One site fails completely | Marked `failed`; the next domain still runs |

Results are saved after every domain, so stopping early keeps finished work.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest -n 4
```

No keys are needed. The tests use real Chromium against a local site that returns 404s,
blocks, timeouts, dropped connections and bot-check pages.

## Limitations

- English pages only; translated copies are skipped.
- Emails shown only inside images or contact forms are not found.
- Job titles and LinkedIn matches from search can be out of date. Check them before outreach.
- The two overview sentences are not checked word by word against the site.
