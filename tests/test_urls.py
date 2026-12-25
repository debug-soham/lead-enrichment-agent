import pytest

from lead_agent.urls import canonical_url, guess_links, normalize_domain, rank_links, same_site


@pytest.mark.parametrize("raw", ["postman.com", " https://www.Postman.com/pricing?x=1 ", "http://postman.com:443", "postman.com."])
def test_domain_forms_are_normalised(raw):
    assert normalize_domain(raw) == "postman.com"


@pytest.mark.parametrize("raw", ["", "   ", "not a domain", "localhost", "http://", "a..com", "http://[bad", "10.0.0.1"])
def test_bad_domains_are_rejected(raw):
    with pytest.raises(ValueError):
        normalize_domain(raw)


def test_same_site_accepts_subdomains_only():
    assert same_site("https://privacy.postman.com/x", "postman.com")
    assert not same_site("https://notpostman.com", "postman.com")
    assert not same_site("https://postman.com.evil.io", "postman.com")


def test_canonical_url_drops_tracking_but_keeps_page_number():
    assert canonical_url("https://a.com/x", "/team/?utm=1&page=2#top") == "https://a.com/team?page=2"


@pytest.mark.parametrize("href", ["mailto:a@b.com", "javascript:void(0)", "/logo.svg", "tel:123", "http://[bad"])
def test_canonical_url_rejects_non_pages(href):
    assert canonical_url("https://a.com", href) is None


def test_ranking_prefers_people_pages_and_drops_noise():
    links = [
        ("https://a.com/pricing", "Pricing"),
        ("https://a.com/blog/our-team", "Our team"),
        ("https://a.com/team", "Team"),
        ("https://www.a.com/team", "Team again"),
        ("https://other.com/about", "About"),
        ("https://a.com/solutions/innovation-teams", "Innovation teams"),
        ("https://a.com/contact-us", "Contact"),
        ("https://a.com/solutions/api-management", "API Management"),
        ("https://a.com/storage", "Storage for any media"),
        ("https://a.com/jp/about", "About"),
    ]
    assert [link.url for link in rank_links(links, "a.com")] == [
        "https://a.com/team",
        "https://a.com/contact-us",
        "https://a.com/pricing",
    ]


def test_guesses_only_fill_gaps():
    known = rank_links([("https://a.com/company", "Company")], "a.com")
    assert [link.url for link in guess_links(known, "https://a.com")] == ["https://a.com/contact"]
