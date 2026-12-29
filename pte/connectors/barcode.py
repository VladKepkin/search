"""Open barcode/GTIN cascade connector: OpenProductsFacts v2 -> OpenFoodFacts v2 -> UPCitemdb trial."""
from __future__ import annotations

import httpx

from ..models import Identifiers, Lead, QueryVariant
from .base import http_client_scope

OPF_API = "https://world.openproductsfacts.org/api/v2/product/{gtin}.json"
OFF_API = "https://world.openfoodfacts.org/api/v2/product/{gtin}.json"
UPCITEMDB_API = "https://api.upcitemdb.com/prod/trial/lookup"


class OpenProductConnector:
    id = "open_barcode"
    tier = "B"
    capabilities = {"lookup_by_id"}

    def __init__(self, *, http_client: httpx.AsyncClient | None = None):
        self.http_client = http_client
        self._upcitemdb_exhausted = False

    async def search(self, q: QueryVariant) -> list[Lead]:
        return []

    async def _try_openfacts(self, c: httpx.AsyncClient, url: str, gtin: str) -> Lead | None:
        try:
            r = await c.get(url)
        except Exception:
            return None
        if r.status_code != 200:
            return None
        try:
            data = r.json()
        except ValueError:
            return None
        if not isinstance(data, dict) or data.get("status") != 1:
            return None
        product = data.get("product") if isinstance(data.get("product"), dict) else {}
        title = product.get("product_name") or product.get("generic_name") or gtin
        brands = product.get("brands") or ""
        snippet = f"{brands} {product.get('quantity') or ''}".strip()
        return Lead(
            url=url,
            title=str(title),
            snippet=snippet,
            connector=self.id,
            tier_hint="B",
            query=f"GTIN:{gtin}",
        )

    async def _try_upcitemdb(self, c: httpx.AsyncClient, gtin: str) -> Lead | None:
        if self._upcitemdb_exhausted:
            return None
        try:
            r = await c.get(UPCITEMDB_API, params={"upc": gtin})
        except Exception:
            self._upcitemdb_exhausted = True
            return None
        if r.status_code == 429 or r.status_code >= 500 or r.status_code == 403:
            self._upcitemdb_exhausted = True
            return None
        if r.status_code != 200:
            return None
        try:
            data = r.json()
        except ValueError:
            self._upcitemdb_exhausted = True
            return None
        items = data.get("items") if isinstance(data, dict) else None
        if not items or not isinstance(items, list):
            return None
        first = items[0] if isinstance(items[0], dict) else {}
        title = first.get("title") or gtin
        snippet = first.get("description") or first.get("brand") or ""
        url = f"{UPCITEMDB_API}?upc={gtin}"
        return Lead(
            url=url,
            title=str(title),
            snippet=str(snippet),
            connector=self.id,
            tier_hint="C",
            query=f"GTIN:{gtin}",
        )

    async def lookup(self, ids: Identifiers) -> list[Lead]:
        if not ids.gtins:
            return []
        out: list[Lead] = []
        async with http_client_scope(self.http_client, timeout=10.0) as c:
            for gtin in ids.gtins:
                lead = await self._try_openfacts(c, OPF_API.format(gtin=gtin), gtin)
                if lead is None:
                    lead = await self._try_openfacts(c, OFF_API.format(gtin=gtin), gtin)
                if lead is None:
                    lead = await self._try_upcitemdb(c, gtin)
                if lead is not None:
                    out.append(lead)
        return out
