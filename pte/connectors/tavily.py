"""Tavily Search API connector. Needs TAVILY_API_KEY."""
from __future__ import annotations

import os
from typing import Any

import httpx

from ..models import Identifiers, Lead, QueryVariant
from .base import check_response, http_client_scope, split_site_operator

TAVILY_SEARCH_URL = "https://api.tavily.com/search"


class TavilyConnector:
    id = "tavily"
    tier = "C"
    capabilities = {"search", "lookup_by_id"}

    def __init__(
        self,
        api_key: str | None = None,
        max_results: int = 10,
        search_depth: str = "basic",
        *,
        http_client: httpx.AsyncClient | None = None,
    ):
        self.key = api_key if api_key is not None else os.getenv("TAVILY_API_KEY")
        self.max_results = max_results
        self.search_depth = search_depth
        self.http_client = http_client

    def available(self) -> bool:
        return bool(self.key)

    async def _search(self, text: str) -> list[Lead]:
        if not self.key:
            return []
        domain, query = split_site_operator(text)
        body: dict[str, Any] = {
            "query": query or text,
            "max_results": self.max_results,
            "search_depth": self.search_depth,
            "include_answer": False,
        }
        if domain:
            body["include_domains"] = [domain]
        async with http_client_scope(self.http_client, timeout=15.0) as c:
            r = await c.post(
                TAVILY_SEARCH_URL,
                json=body,
                headers={"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"},
            )
        check_response(r)
        return [
            Lead(
                url=it["url"],
                title=it.get("title", ""),
                snippet=it.get("content", ""),
                connector=self.id,
                query=text,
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
