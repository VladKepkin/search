"""Wikidata as identifier hub (tier B): entity search + GTIN (P3962), model number, manufacturer (P176)."""
from __future__ import annotations

import httpx

from ..models import Identifiers, Lead, QueryVariant
from .base import check_response, http_client_scope

API = "https://www.wikidata.org/w/api.php"
WIKIDATA_UA = "ProductTruthEngine/0.3 (https://github.com/VladKepkin/search)"


class WikidataConnector:
    id = "wikidata"
    tier = "B"
    capabilities = {"search"}
    max_concurrency = 3
    min_interval_sec = 0.2

    def __init__(self, *, http_client: httpx.AsyncClient | None = None):
        self.http_client = http_client

    async def search(self, q: QueryVariant) -> list[Lead]:
        text = q.text.replace('"', "")
        async with http_client_scope(
            self.http_client,
            timeout=12.0,
            headers={"User-Agent": WIKIDATA_UA},
        ) as c:
            r = await c.get(
                API,
                params={
                    "action": "wbsearchentities",
                    "search": text,
                    "language": "en",
                    "format": "json",
                    "limit": 5,
                },
            )
        check_response(r)
        hits = r.json().get("search", [])
        return [
            Lead(
                url=f"https://www.wikidata.org/wiki/Special:EntityData/{h['id']}.json",
                title=h.get("label", ""),
                snippet=h.get("description", ""),
                connector=self.id,
                tier_hint="B",
                query=q.text,
            )
            for h in hits
        ]

    async def lookup(self, ids: Identifiers) -> list[Lead]:
        return []
