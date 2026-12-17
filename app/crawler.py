"""Opt-in, same-origin website text crawler for local dataset collection.

Network access occurs only when the user explicitly starts a crawl. The rest of
Local AI Studio remains local-only. The crawler obeys robots.txt, limits page
count/depth/bytes, throttles requests, and rejects non-public destinations.
"""
from collections import deque
from html.parser import HTMLParser
import ipaddress
import socket
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin, urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


USER_AGENT = "LocalAIStudioResearchBot/1.0 (+local user initiated)"
MAX_PAGE_BYTES = 2 * 1024 * 1024


class PageParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.links = []
        self.title_parts = []
        self._skip_depth = 0
        self._title_depth = 0

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        attrs = dict(attrs)
        if tag in {"script", "style", "noscript", "svg", "canvas", "iframe"}:
            self._skip_depth += 1
        if tag == "title":
            self._title_depth += 1
        if tag == "a" and attrs.get("href"):
            self.links.append(attrs["href"])

    def handle_endtag(self, tag):
        tag = tag.lower()
        if tag in {"script", "style", "noscript", "svg", "canvas", "iframe"} and self._skip_depth:
            self._skip_depth -= 1
        if tag == "title" and self._title_depth:
            self._title_depth -= 1
        if tag in {"p", "div", "br", "li", "h1", "h2", "h3", "h4", "tr"}:
            self.parts.append("\n")

    def handle_data(self, data):
        if self._skip_depth:
            return
        value = data.strip()
        if not value:
            return
        self.parts.append(value)
        if self._title_depth:
            self.title_parts.append(value)

    def result(self):
        import re
        text = re.sub(r"[ \t\r\f\v]+", " ", " ".join(self.parts))
        text = re.sub(r" *\n *", "\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        title = " ".join(self.title_parts).strip()
        return title, text, list(self.links)


def normalize_url(base_url, candidate):
    """Resolve an HTTP(S) URL, dropping fragments and rejecting credentials."""
    joined = urljoin(base_url, candidate)
    parsed = urlsplit(joined)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
        return None
    if parsed.username or parsed.password or parsed.port not in (None, 80, 443):
        return None
    host = parsed.hostname.lower().rstrip(".")
    netloc = host
    if parsed.port:
        netloc += ":" + str(parsed.port)
    path = parsed.path or "/"
    return urlunsplit((parsed.scheme.lower(), netloc, path, parsed.query, ""))


def _assert_public_host(hostname):
    try:
        literal = ipaddress.ip_address(hostname)
        addresses = [literal]
    except ValueError:
        try:
            addresses = [ipaddress.ip_address(item[4][0]) for item in socket.getaddrinfo(hostname, None)]
        except OSError as exc:
            raise ValueError(f"לא ניתן לפתור את שם המתחם {hostname}: {exc}")
    if not addresses or any(not address.is_global for address in addresses):
        raise ValueError("הסריקה מותרת רק לכתובות ציבוריות, ולא לרשת מקומית או לכתובות פרטיות.")


class _SameOriginRedirect(HTTPRedirectHandler):
    def __init__(self, origin):
        self.origin = origin
        super().__init__()

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        parsed = urlsplit(newurl)
        origin = (parsed.scheme.lower(), (parsed.hostname or "").lower(), parsed.port or (443 if parsed.scheme.lower() == "https" else 80))
        if origin != self.origin:
            raise HTTPError(newurl, code, "Cross-origin redirect blocked", headers, fp)
        _assert_public_host(parsed.hostname or "")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _opener_for(origin):
    return build_opener(_SameOriginRedirect(origin))


def _read_limited(response, limit=MAX_PAGE_BYTES):
    chunks = []
    total = 0
    while True:
        chunk = response.read(min(65536, limit + 1 - total))
        if not chunk:
            break
        total += len(chunk)
        if total > limit:
            raise ValueError("העמוד גדול ממגבלת 2MB ולכן דולג.")
        chunks.append(chunk)
    return b"".join(chunks)


def _fetch(url, opener, timeout):
    request = Request(url, headers={"User-Agent": USER_AGENT, "Accept": "text/html,application/xhtml+xml"})
    with opener.open(request, timeout=timeout) as response:
        content_type = response.headers.get("Content-Type", "").lower()
        if "text/html" not in content_type and "application/xhtml+xml" not in content_type:
            return None
        raw = _read_limited(response)
        charset = response.headers.get_content_charset() or "utf-8"
        return raw.decode(charset, errors="replace"), response.geturl()


def crawl_site(start_url, max_pages=100, max_depth=3, delay_seconds=1.0, timeout=12, progress=None):
    """Crawl a single public origin and return extracted text pages."""
    start = normalize_url(start_url, start_url)
    if not start:
        raise ValueError("יש להזין כתובת HTTP או HTTPS תקינה.")
    parsed_start = urlsplit(start)
    hostname = parsed_start.hostname or ""
    _assert_public_host(hostname)
    origin = (
        parsed_start.scheme,
        hostname,
        parsed_start.port or (443 if parsed_start.scheme == "https" else 80),
    )
    opener = _opener_for(origin)
    max_pages = min(max(int(max_pages), 1), 1000)
    max_depth = min(max(int(max_depth), 0), 10)
    delay_seconds = min(max(float(delay_seconds), 0.5), 5.0)
    timeout = min(max(int(timeout), 3), 30)

    from urllib.robotparser import RobotFileParser
    robots_url = urlunsplit((parsed_start.scheme, parsed_start.netloc, "/robots.txt", "", ""))
    robots = RobotFileParser()
    try:
        request = Request(robots_url, headers={"User-Agent": USER_AGENT})
        with opener.open(request, timeout=timeout) as response:
            robots.parse(response.read(512 * 1024).decode("utf-8", errors="replace").splitlines())
    except HTTPError as exc:
        if exc.code == 404:
            robots.parse([])
        else:
            raise ValueError(f"לא ניתן לאמת robots.txt (HTTP {exc.code}); הסריקה הופסקה.")
    except (URLError, OSError, TimeoutError) as exc:
        raise ValueError(f"לא ניתן לקרוא robots.txt; הסריקה הופסקה: {exc}")

    advertised_delay = robots.crawl_delay(USER_AGENT) or robots.crawl_delay("*") or 0
    delay_seconds = min(max(delay_seconds, float(advertised_delay)), 10.0)
    queue = deque([(start, 0)])
    visited = set()
    max_visited = max_pages * 4
    pages = []
    skipped = []
    last_request = 0.0
    while queue and len(pages) < max_pages and len(visited) < max_visited:
        url, depth = queue.popleft()
        if url in visited:
            continue
        visited.add(url)
        if not robots.can_fetch(USER_AGENT, url):
            skipped.append({"url": url, "reason": "blocked_by_robots"})
            continue
        wait = delay_seconds - (time.monotonic() - last_request)
        if wait > 0:
            time.sleep(wait)
        last_request = time.monotonic()
        try:
            fetched = _fetch(url, opener, timeout)
            if fetched is None:
                skipped.append({"url": url, "reason": "not_html"})
                continue
            html, final_url = fetched
            parser = PageParser()
            parser.feed(html)
            title, text, links = parser.result()
            if len(text) >= 80:
                pages.append({"url": final_url, "title": title, "text": text[:100000], "depth": depth})
                if progress:
                    progress(len(pages), max_pages, final_url)
            if depth < max_depth:
                for href in links[:500]:
                    candidate = normalize_url(final_url, href)
                    if not candidate:
                        continue
                    parsed = urlsplit(candidate)
                    if (parsed.scheme, parsed.hostname, parsed.port or (443 if parsed.scheme == "https" else 80)) != origin:
                        continue
                    if candidate not in visited:
                        queue.append((candidate, depth + 1))
        except (HTTPError, URLError, OSError, TimeoutError, ValueError) as exc:
            skipped.append({"url": url, "reason": str(exc)[:240]})
    return {"start_url": start, "pages": pages, "skipped": skipped, "visited": len(visited)}
