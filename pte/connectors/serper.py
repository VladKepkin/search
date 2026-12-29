"""Google results via serper.dev. Needs SERPER_API_KEY. Supports site:/filetype: operators."""
from __future__ import annotations

import os

import httpx

from ..models import Identifiers, Lead, QueryVariant
from .base import check_response, http_client_scope


class SerperConnector:
    id = "serper_google"
    tier = "C"
    capabilities = {"search", "lookup_by_id"}

    def __init__(
        self,
        api_key: str | None = None,
        num: int = 10,
        gl: str = "us",
        hl: str = "en",
        *,
        http_client: httpx.AsyncClient | None = None,
    ):
        self.key = api_key or os.getenv("SERPER_API_KEY")
        self.num = num
        self.gl = gl
        self.hl = hl
        self.http_client = http_client

    def available(self) -> bool:
        return bool(self.key)

    async def _search(self, text: str, hl: str | None = None) -> list[Lead]:
        async with http_client_scope(self.http_client, timeout=12.0) as c:
            r = await c.post(
                "https://google.serper.dev/search",
                json={"q": text, "num": self.num, "gl": self.gl, "hl": hl or self.hl},
                headers={"X-API-KEY": self.key or ""},
            )
        check_response(r)
        return [
            Lead(
                url=it["link"],
                title=it.get("title", ""),
                snippet=it.get("snippet", ""),
                connector=self.id,
                query=text,
            )
            for it in r.json().get("organic", [])
        ]

    async def search(self, q: QueryVariant) -> list[Lead]:
        return await self._search(q.text, hl=q.lang)

    async def lookup(self, ids: Identifiers) -> list[Lead]:
        out: list[Lead] = []
        for key in ids.gtins + ([ids.mpn] if ids.mpn else []):
            out += await self._search(f'"{key}"')
        return out
