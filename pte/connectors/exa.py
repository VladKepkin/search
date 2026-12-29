"""Exa neural search & findSimilar API connector. Needs EXA_API_KEY."""
from __future__ import annotations

import os
from typing import Any

import httpx

from ..models import Identifiers, Lead, QueryVariant
from .base import check_response, http_client_scope, split_site_operator

EXA_SEARCH_URL = "https://api.exa.ai/search"
EXA_FIND_SIMILAR_URL = "https://api.exa.ai/findSimilar"


class ExaConnector:
    id = "exa"
    tier = "C"
    capabilities = {"search", "lookup_by_id", "find_similar"}

    def __init__(
        self,
        api_key: str | None = None,
        num_results: int = 10,
        *,
        http_client: httpx.AsyncClient | None = None,
    ):
        self.key = api_key if api_key is not None else os.getenv("EXA_API_KEY")
        self.num_results = num_results
        self.http_client = http_client

    def available(self) -> bool:
        return bool(self.key)

    def _headers(self) -> dict[str, str]:
        return {"x-api-key": self.key or "", "Content-Type": "application/json"}

    async def _search(self, text: str) -> list[Lead]:
        if not self.key:
            return []
        domain, query = split_site_operator(text)
        body: dict[str, Any] = {
            "query": query or text,
            "numResults": self.num_results,
        }
        if domain:
            body["includeDomains"] = [domain]
        async with http_client_scope(self.http_client, timeout=15.0) as c:
            r = await c.post(EXA_SEARCH_URL, json=body, headers=self._headers())
        check_response(r)
        return [
            Lead(
                url=it["url"],
                title=it.get("title", ""),
                snippet=it.get("text", "") or it.get("snippet", ""),
                connector=self.id,
                query=text,
            )
            for it in r.json().get("results", [])
            if it.get("url")
        ]

    async def find_similar(self, url: str, num_results: int = 5) -> list[Lead]:
        if not self.key:
            return []
        body: dict[str, Any] = {"url": url, "numResults": num_results}
        async with http_client_scope(self.http_client, timeout=15.0) as c:
            r = await c.post(EXA_FIND_SIMILAR_URL, json=body, headers=self._headers())
        check_response(r)
        return [
            Lead(
                url=it["url"],
                title=it.get("title", ""),
                snippet=it.get("text", "") or it.get("snippet", ""),
                connector=self.id,
                query=f"similar:{url}",
            )
            for it in r.json().get("results", [])
            if it.get("url")
        ]

    async def search(self, q: QueryVariant) -> list[Lead]:
        return await self._search(q.text)

    async def lookup(self, ids: Identifiers) -> list[Lead]:
        out: list[Lead] = []
        for key in ids.gtins + ([ids.mpn] if ids.mpn else []):
            out += await self._search(f'"{key}"')
        return out
