"""SearXNG JSON search connector (self-hosted meta-search). Needs SEARXNG_URL."""
from __future__ import annotations

import os

import httpx

from ..models import Identifiers, Lead, QueryVariant
from .base import NonRetryableConnectorError, check_response, http_client_scope


class SearXNGConnector:
    id = "searxng"
    tier = "C"
    capabilities = {"search", "lookup_by_id"}

    def __init__(
        self,
        base_url: str | None = None,
        engines: str | None = None,
        max_results: int = 10,
        *,
        http_client: httpx.AsyncClient | None = None,
    ):
        raw_url = base_url if base_url is not None else os.getenv("SEARXNG_URL")
        self.base_url = raw_url.rstrip("/") if raw_url else None
        raw_engines = engines if engines is not None else os.getenv("SEARXNG_ENGINES")
        self.engines = raw_engines.strip() if raw_engines and raw_engines.strip() else None
        self.max_results = max_results
        self.http_client = http_client

    def available(self) -> bool:
        return bool(self.base_url)

    async def _search(self, text: str, lang: str | None = None) -> list[Lead]:
        if not self.base_url:
            return []
        params: dict[str, str] = {"q": text, "format": "json"}
        if self.engines:
            params["engines"] = self.engines
        if lang:
            params["language"] = lang
        async with http_client_scope(self.http_client, timeout=12.0) as c:
            r = await c.get(f"{self.base_url}/search", params=params)
        if r.status_code == 403:
            raise NonRetryableConnectorError(
                "SearXNG returned HTTP 403 (ensure JSON format is enabled in settings.yml)",
                status_code=403,
            )
        check_response(r)
        try:
            payload = r.json()
        except ValueError as exc:
            raise NonRetryableConnectorError(f"SearXNG returned invalid JSON: {exc}") from exc
        if not isinstance(payload, dict):
            raise NonRetryableConnectorError("SearXNG returned unexpected JSON payload")
        results = payload.get("results", [])
        out: list[Lead] = []
        for it in results[: self.max_results]:
            url = it.get("url")
            if not url:
                continue
            out.append(
                Lead(
                    url=url,
                    title=it.get("title", ""),
                    snippet=it.get("content", ""),
                    connector=self.id,
                    query=text,
                )
            )
        return out

    async def search(self, q: QueryVariant) -> list[Lead]:
        return await self._search(q.text, lang=q.lang)

    async def lookup(self, ids: Identifiers) -> list[Lead]:
        out: list[Lead] = []
        for key in ids.gtins + ([ids.mpn] if ids.mpn else []):
            out += await self._search(f'"{key}"')
        return out
