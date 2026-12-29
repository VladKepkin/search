"""Wayback Machine CDX: recover manufacturer/retailer pages for discontinued products (tier inherits from origin domain)."""
from __future__ import annotations

import re

import httpx

from ..models import Identifiers, Lead, QueryVariant
from .base import check_response, http_client_scope

CDX = "https://web.archive.org/cdx/search/cdx"
_QUOTED_RE = re.compile(r'"([^"]+)"')
_SITE_RE = re.compile(r"site:\S+", re.I)
_TOKEN_RE = re.compile(r"[a-z0-9]+", re.I)
_STOP_WORDS = frozenset({
    "specifications",
    "datasheet",
    "technical",
    "data",
    "technische",
    "daten",
    "характеристики",
    "pdf",
})


def extract_wayback_tokens(text: str) -> list[str]:
    if not text:
        return []
    for m in _QUOTED_RE.finditer(text):
        phrase = m.group(1).strip()
        if any(ch.isdigit() for ch in phrase) or len(phrase) >= 4:
            toks = [t.lower() for t in _TOKEN_RE.findall(phrase)]
            if toks:
                return toks

    cleaned = _SITE_RE.sub(" ", text)
    words = [w for w in cleaned.split() if w.lower().strip(".,;:()[]{}\"'") not in _STOP_WORDS]
    toks: list[str] = []
    for w in words:
        toks.extend(t.lower() for t in _TOKEN_RE.findall(w))
    return toks


class WaybackConnector:
    id = "wayback"
    tier = "C"
    capabilities = {"search", "lookup_by_id"}
    max_concurrency = 2
    min_interval_sec = 0.5

    def __init__(
        self,
        domains: list[str],
        limit: int = 20,
        *,
        http_client: httpx.AsyncClient | None = None,
    ):
        self.domains = list(domains)
        self.limit = limit
        self.http_client = http_client
        self._seen_queries: set[tuple[str, str]] = set()

    async def _query_cdx(self, tokens: list[str], query_label: str) -> list[Lead]:
        if not tokens or not self.domains:
            return []
        pattern = "[-_/.]?".join(re.escape(t) for t in tokens)
        if len("".join(tokens)) < 4:
            return []
        newest_by_orig: dict[str, str] = {}
        async with http_client_scope(self.http_client, timeout=15.0) as c:
            for d in self.domains:
                cache_key = (d.lower(), pattern)
                if cache_key in self._seen_queries:
                    continue
                self._seen_queries.add(cache_key)
                params = {
                    "url": f"{d}/*",
                    "output": "json",
                    "filter": ["statuscode:200", f"urlkey:.*{pattern}.*"],
                    "collapse": "urlkey",
                    "limit": self.limit,
                    "fl": "timestamp,original",
                }
                r = await c.get(CDX, params=params)
                check_response(r)
                rows = r.json()[1:] if r.text.strip() else []
                for ts, orig in rows:
                    prev = newest_by_orig.get(orig)
                    if prev is None or str(ts) > prev:
                        newest_by_orig[orig] = str(ts)
        return [
            Lead(
                url=f"https://web.archive.org/web/{ts}id_/{orig}",
                title=orig,
                connector=self.id,
                tier_hint="A",
                query=query_label,
            )
            for orig, ts in newest_by_orig.items()
        ]

    async def search(self, q: QueryVariant) -> list[Lead]:
        tokens = extract_wayback_tokens(q.text)
        return await self._query_cdx(tokens, q.text)

    async def lookup(self, ids: Identifiers) -> list[Lead]:
        out: list[Lead] = []
        keys: list[str] = []
        if ids.mpn:
            keys.append(ids.mpn)
        keys.extend(ids.gtins)
        for key in keys:
            tokens = [t.lower() for t in _TOKEN_RE.findall(key)]
            if tokens:
                out.extend(await self._query_cdx(tokens, f'"{key}"'))
        return out
