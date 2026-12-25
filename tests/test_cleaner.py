from lead_agent.cleaner import clean_page, find_emails, normalize_linkedin

PAGE = """
<html><head><title>Acme | About</title><meta name="description" content="Acme builds rockets.">
<style>.x{color:red}</style>
<script type="application/ld+json">
{"@graph":[{"@type":"Organization","name":"Acme","email":"hello@rockets.io","founder":[{"name":"Ada Byron"},null]}]}</script>
<script type="application/ld+json">{broken</script></head>
<body><header><a href="/login">Log in</a></header>
<nav><a href="/team?utm_source=x">Team</a></nav>
<svg><text>vector</text></svg><script>var a="spy@rockets.io"</script>
<div id="onetrust-banner">We value cookies</div>
<main><header><h1>About us</h1></header>
<div><h3>Grace Hopper</h3><p>Chief Engineer</p><a href="https://uk.linkedin.com/in/Grace-H/?trk=1">in</a></div>
<p>A long sentence that is repeated on many pages of this website.</p>
<p>A long sentence that is repeated on many pages of this website.</p></main>
<footer><a href="mailto:Sales@rockets.io?subject=Hi">Sales</a><a href="/privacy">Privacy</a></footer>
</body></html>"""


def test_keeps_meaning_and_drops_boilerplate():
    text = clean_page(PAGE, "https://rockets.io/about").text
    assert "# About us" in text
    assert "### Grace Hopper\nChief Engineer" in text
    assert "https://www.linkedin.com/in/grace-h" in text
    assert "founders: Ada Byron" in text
    for junk in ("color:red", "vector", "cookies", "Log in", "Privacy", "spy@", "<"):
        assert junk not in text
    assert text.count("A long sentence") == 1


def test_collects_links_and_emails_before_stripping():
    page = clean_page(PAGE, "https://rockets.io/about")
    assert page.emails == ["sales@rockets.io", "hello@rockets.io"]
    assert ("https://rockets.io/team", "Team") in page.links
    assert ("https://rockets.io/privacy", "Privacy") in page.links


def test_lines_seen_on_other_pages_are_dropped():
    seen: set[str] = set()
    clean_page(PAGE, "https://rockets.io/a", seen)
    assert "A long sentence" not in clean_page(PAGE, "https://rockets.io/b", seen).text


def test_cloudflare_protected_email_is_decoded():
    key, address = 0x42, "help@rockets.io"
    encoded = bytes([key, *(ord(c) ^ key for c in address)]).hex()
    page = clean_page(f'<p>Write to <a data-cfemail="{encoded}">[email protected]</a></p><i data-cfemail="zz"></i>', "https://rockets.io")
    assert page.emails == [address]


def test_email_filter():
    text = "Mail info@vapi.ai. Not logo@2x.png, you@company.com, jane@example.com or a@b."
    assert find_emails(text) == ["info@vapi.ai"]


def test_linkedin_people_only():
    assert normalize_linkedin("https://www.linkedin.com/in/Jane-Doe-1/?x=1") == "https://www.linkedin.com/in/jane-doe-1"
    assert normalize_linkedin("https://www.linkedin.com/company/acme") is None
    assert normalize_linkedin("https://evil.com/https://linkedin.com/in/x") is None


def test_blockquotes_are_marked_as_quotations():
    text = clean_page("<blockquote><p>Great product</p><p>Ann Lee</p></blockquote>", "https://a.com").text
    assert text == "“Great product\nAnn Lee"


def test_empty_and_broken_html():
    assert clean_page("", "https://a.com").text == ""
    assert "hi there" in clean_page("<div><p>hi there<div></span>", "https://a.com").text
