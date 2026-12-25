"""A local website that misbehaves on purpose."""

from __future__ import annotations

import threading
import time
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

FILLER = "<p>Rockets for everyone who would like to visit space at a fair price today.</p>"
HOME = f"""<html><head><title>Rockets</title></head><body><nav>
<a href="/team">Team</a><a href="/blocked/contact">Contact</a><a href="/pricing">Pricing</a></nav>
<main><h1>Rockets Inc</h1>{FILLER}</main><footer><a href="mailto:hello@rockets.test">Mail</a></footer></body></html>"""
TEAM = f"""<html><head><title>Team</title></head><body><main>{FILLER}<div id="t"></div>
<button onclick="this.remove();document.querySelector('#t').insertAdjacentHTML('beforeend','<p>Alan Turing</p><p>CTO</p>')">Load more</button>
</main><script>setTimeout(()=>{{document.querySelector('#t').insertAdjacentHTML('afterbegin',
'<h3>Grace Hopper</h3><p>CEO</p><a href="https://linkedin.com/in/grace-hopper">in</a>')}},150)</script></body></html>"""
PAGES = {
    "/": (200, HOME),
    "/team": (200, TEAM),
    "/pricing": (200, f"<title>Pricing</title><main><h1>Plans</h1>{FILLER}</main>"),
    "/blocked/contact": (403, "<title>Forbidden</title>"),
    "/challenge": (200, "<title>Just a moment...</title><p>Checking your browser before you continue to the site, please wait</p>"),
    "/soft404": (200, f"<title>Page not found</title>{FILLER}"),
    "/empty": (200, "<title>x</title><div></div>"),
    "/private/x": (200, FILLER),
    "/mentions": (200, f"<title>Security guide</title>{FILLER * 20}<p>Access denied errors explained.</p>"),
}


class _Handler(BaseHTTPRequestHandler):
    hits: Counter[str] = Counter()

    def do_GET(self) -> None:
        path = self.path.split("?")[0]
        self.hits[path] += 1
        if path == "/robots.txt":
            return self._send(200, "User-agent: *\nDisallow: /private/", "text/plain")
        if path == "/hang":
            time.sleep(3)
        if path == "/drop":
            return self.connection.close()
        if path in ("/flaky", "/limited") and self.hits[path] == 1:
            return self._send(503 if path == "/flaky" else 429, "busy", headers={"Retry-After": "0"})
        if path in ("/flaky", "/limited"):
            return self._send(200, f"<title>ok</title>{FILLER}")
        if path == "/file":
            return self._send(200, "data", "application/zip", {"Content-Disposition": "attachment; filename=a.zip"})
        status, body = PAGES.get(path, (404, "<title>404</title>"))
        self._send(status, body)

    def _send(self, status: int, body: str, kind: str = "text/html", headers: dict[str, str] | None = None) -> None:
        self.send_response(status)
        for name, value in {"Content-Type": kind, **(headers or {})}.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body.encode())

    def log_message(self, *args: object) -> None:
        pass


@pytest.fixture
def site():
    _Handler.hits.clear()
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    server.daemon_threads = True
    server.handle_error = lambda *args: None
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()
