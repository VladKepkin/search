"""Open Icecat live JSON API connector (tier B): lookup by GTIN or Brand+ProductCode."""
from __future__ import annotations

import os
from urllib.parse import urlencode

import httpx

from ..models import Identifiers, Lead, QueryVariant
from .base import check_response, http_client_scope

ICECAT_API_URL = "https://live.icecat.biz/api/"
_QUIET_STATUSES = frozenset({400, 403, 404})


class IcecatConnector:
    id = "icecat"
    tier = "B"
    capabilities = {"lookup_by_id"}

    def __init__(
        self,
        username: str | None = None,
        lang: str = "en",
        *,
        brand: str | None = None,
        http_client: httpx.AsyncClient | None = None,
    ):
        self.username = username or os.getenv("ICECAT_USERNAME") or "openIcecat-live"
        self.lang = lang
        self.brand = brand
        self.http_client = http_client

    async def search(self, q: QueryVariant) -> list[Lead]:
        return []

    async def _fetch_one(self, c: httpx.AsyncClient, params: dict[str, str], query_label: str) -> tuple[str | None, Lead | None]:
        r = await c.get(ICECAT_API_URL, params=params)
        if r.status_code in _QUIET_STATUSES:
            return None, None
        check_response(r)
        payload = r.json()
        data = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(data, dict):
            return None, None
        general = data.get("GeneralInfo") if isinstance(data.get("GeneralInfo"), dict) else {}
        icecat_id = general.get("IcecatId") or data.get("IcecatId")
        if icecat_id is None:
            return None, None
        icecat_id_str = str(icecat_id)
        title = general.get("Title") or general.get("ProductName") or f"Icecat {icecat_id_str}"
        summary_info = general.get("SummaryDescription") if isinstance(general.get("SummaryDescription"), dict) else {}
        snippet = summary_info.get("ShortSummaryDescription") or summary_info.get("LongSummaryDescription") or ""
        req_url = f"{ICECAT_API_URL}?{urlencode(params)}"
        lead = Lead(
            url=req_url,
            title=str(title),
            snippet=str(snippet),
            connector=self.id,
            tier_hint="B",
            query=query_label,
        )
        return icecat_id_str, lead

    async def lookup(self, ids: Identifiers, *, brand: str | None = None) -> list[Lead]:
        if not ids.any():
            return []
        eff_brand = brand or self.brand
        requests: list[tuple[dict[str, str], str]] = []
        for gtin in ids.gtins:
            requests.append(
                (
                    {"UserName": self.username, "Language": self.lang, "GTIN": gtin},
                    f'GTIN:{gtin}',
                )
            )
        if eff_brand and ids.mpn:
            requests.append(
                (
                    {
                        "UserName": self.username,
                        "Language": self.lang,
                        "Brand": eff_brand,
                        "ProductCode": ids.mpn,
                    },
                    f"{eff_brand}:{ids.mpn}",
                )
            )
        if not requests:
            return []

        seen_ids: set[str] = set()
        out: list[Lead] = []
        async with http_client_scope(self.http_client, timeout=12.0) as c:
            for params, label in requests:
                icecat_id, lead = await self._fetch_one(c, params, label)
                if icecat_id and lead and icecat_id not in seen_ids:
                    seen_ids.add(icecat_id)
                    out.append(lead)
        return out
