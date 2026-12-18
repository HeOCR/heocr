"""Bounded same-origin requests for the eScriptorium REST API."""

import json
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener


class BridgeError(Exception):
    """A message safe to show in a worker log."""


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


class Client:
    def __init__(self, site, token):
        url = urlsplit(site)
        if (
            (
                url.scheme != "https"
                and not (url.scheme == "http" and url.hostname in ("127.0.0.1", "::1", "localhost"))
            )
            or not url.hostname
            or url.username is not None
            or url.query
            or url.fragment
        ):
            raise BridgeError("Use an HTTPS site URL or a loopback HTTP URL without credentials.")
        if not token or not token.isascii() or not token.isalnum():
            raise BridgeError("Set ESCRIPTORIUM_TOKEN to the API token.")
        self._origin = (url.scheme, url.hostname, url.port)
        self._site = site.rstrip("/") + "/"
        self._token = token
        self._opener = build_opener(ProxyHandler({}), _NoRedirect())

    def _request(self, path, payload=None, *, image=False):
        target = urljoin(self._site, path)
        url = urlsplit(target)
        if url.username is not None or (url.scheme, url.hostname, url.port) != self._origin:
            raise BridgeError("Refusing a URL outside the eScriptorium origin.")
        headers = {
            "Authorization": "Token " + self._token,
            "User-Agent": "research-crawler/1.0",
        }
        data = None
        if payload is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = Request(target, data=data, headers=headers)
        limit = (128 if image else 32) * 1024**2
        try:
            with self._opener.open(req, timeout=90) as response:
                result = response.read(limit + 1)
        except HTTPError as exc:
            exc.close()
            raise BridgeError(f"eScriptorium returned HTTP {exc.code}.") from None
        except (URLError, OSError):
            raise BridgeError("eScriptorium connection failed.") from None
        if len(result) > limit:
            raise BridgeError("Response exceeded the worker size limit.")
        if image:
            return result
        try:
            return json.loads(result)
        except (ValueError, UnicodeError):
            raise BridgeError("Expected JSON from eScriptorium.") from None

    def image(self, uri):
        return self._request(uri, image=True)

    def post(self, path, data):
        return self._request(path, data)

    def items(self, path):
        """Support both plain arrays and DRF pagination, including relative links."""
        seen = set()
        current = urljoin(self._site, path)
        while current:
            if current in seen:
                raise BridgeError("Repeated pagination link.")
            seen.add(current)
            page = self._request(current)
            if isinstance(page, list):
                yield from page
                return
            if not isinstance(page, dict) or not isinstance(page.get("results"), list):
                raise BridgeError("Unexpected eScriptorium list response.")
            yield from page["results"]
            current = urljoin(current, page["next"]) if page.get("next") else None
