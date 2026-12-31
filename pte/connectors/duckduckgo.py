"""DuckDuckGo HTML endpoint: no API key. Rate-limit friendly; used as the zero-cost baseline index."""
from __future__ import annotations

from urllib.parse import parse_qs, unquote, urlsplit

import httpx
from selectolax.parser import HTMLParser

from ..models import Identifiers, Lead, QueryVariant
from .base import NonRetryableConnectorError, check_response, http_client_scope

BROWSER_UA = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)


def decode_ddg_url(href: str) -> str | None:
    if not href:
        return None
    raw = href.strip()
    if raw.startswith("//"):
        raw = f"https:{raw}"
    parsed = urlsplit(raw)
    if "/y.js" in parsed.path.lower():
        return None
    if parsed.netloc.lower().endswith("duckduckgo.com") and parsed.path.startswith("/l/"):
        qs = parse_qs(parsed.query)
        uddg = qs.get("uddg")
        if not uddg or not uddg[0]:
            return None
        target = unquote(uddg[0]).strip()
        if "/y.js" in urlsplit(target).path.lower():
            return None
        return target if target.startswith(("http://", "https://")) else None
    if parsed.scheme.lower() in ("http", "https"):
        return raw
    return None


class DuckDuckGoConnector:
    id = "duckduckgo"
    tier = "C"
    capabilities = {"search", "lookup_by_id"}
    max_concurrency = 1
    min_interval_sec = 1.2

    def __init__(self, max_results: int = 10, timeout: float = 8.0, *, http_client: httpx.AsyncClient | None = None):
        self.max_results = max_results
        self.timeout = timeout
        self.http_client = http_client

    async def _search(self, text: str) -> list[Lead]:
        async with http_client_scope(
            self.http_client,
            timeout=self.timeout,
            headers={"User-Agent": BROWSER_UA},
            follow_redirects=True,
        ) as c:
            r = await c.post("https://html.duckduckgo.com/html/", data={"q": text})
        if r.status_code == 202:
            raise NonRetryableConnectorError(
                f"DuckDuckGo anti-bot challenge (HTTP {r.status_code})",
                status_code=r.status_code,
            )
        check_response(r)
        body = r.text
        low = body.lower()
        if "anomaly-modal" in low or "challenge-form" in low:
            raise NonRetryableConnectorError(
                f"DuckDuckGo anti-bot challenge (HTTP {r.status_code})",
                status_code=r.status_code,
            )

        tree = HTMLParser(body)
        out: list[Lead] = []
        for res in tree.css("div.result"):
            cls = res.attributes.get("class") or ""
            if "result--ad" in cls.split():
                continue
            a = res.css_first("a.result__a")
            sn = res.css_first("a.result__snippet")
            if not a or not a.attributes.get("href"):
                continue
            url = decode_ddg_url(a.attributes["href"])
            if not url:
                continue
            out.append(
                Lead(
                    url=url,
                    title=a.text(strip=True),
                    snippet=sn.text(strip=True) if sn else "",
                    connector=self.id,
                    query=text,
                )
            )
            if len(out) >= self.max_results:
                break
        return out

    async def search(self, q: QueryVariant) -> list[Lead]:
        return await self._search(q.text)

    async def lookup(self, ids: Identifiers) -> list[Lead]:
        out: list[Lead] = []
        for key in ids.gtins + ([ids.mpn] if ids.mpn else []):
            out += await self._search(f'"{key}"')
        return out
