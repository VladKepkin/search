from __future__ import annotations

from collections.abc import Iterable

import httpx

from ..ontology import brand_domains
from .barcode import OpenProductConnector
from .base import (
    ConnectorError,
    ConnectorRegistry,
    NonRetryableConnectorError,
    RateLimiter,
    RetryableConnectorError,
    SourceConnector,
)
from .brave import BraveConnector
from .duckduckgo import DuckDuckGoConnector
from .exa import ExaConnector
from .fixture import FixtureConnector
from .icecat import IcecatConnector
from .searxng import SearXNGConnector
from .serper import SerperConnector
from .tavily import TavilyConnector
from .wayback import WaybackConnector
from .wikidata import WikidataConnector


def target_wayback_domains(brand: str | None = None, explicit_tier_a: Iterable[str] = ()) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for d in list(explicit_tier_a) + brand_domains(brand):
        norm = d.strip().lower().removeprefix("www.")
        if norm and norm not in seen:
            seen.add(norm)
            out.append(norm)
    return out


def build_live_connectors(
    *,
    mode: str = "standard",
    brand: str | None = None,
    tier_a: Iterable[str] = (),
    searxng_url: str | None = None,
    ddg_fallback: bool = True,
    enable_barcode: bool = True,
    http_client: httpx.AsyncClient | None = None,
) -> tuple[list[SourceConnector], list[SourceConnector]]:
    primary: list[SourceConnector] = []
    fallback: list[SourceConnector] = []

    searx = SearXNGConnector(base_url=searxng_url, http_client=http_client)
    if searx.available():
        primary.append(searx)

    brave = BraveConnector(http_client=http_client)
    if brave.available():
        primary.append(brave)

    serper = SerperConnector(http_client=http_client)
    if serper.available():
        primary.append(serper)

    tavily = TavilyConnector(http_client=http_client)
    if tavily.available():
        primary.append(tavily)

    exa = ExaConnector(http_client=http_client)
    if exa.available():
        primary.append(exa)

    has_web_search = bool(primary)
    primary.append(WikidataConnector(http_client=http_client))
    primary.append(IcecatConnector(brand=brand, http_client=http_client))

    if enable_barcode:
        primary.append(OpenProductConnector(http_client=http_client))

    wb_domains = target_wayback_domains(brand, tier_a)
    if mode == "deep" and wb_domains:
        primary.append(WaybackConnector(domains=wb_domains, http_client=http_client))

    if ddg_fallback:
        ddg = DuckDuckGoConnector(http_client=http_client)
        if has_web_search:
            fallback.append(ddg)
        else:
            primary.append(ddg)

    return primary, fallback


__all__ = [
    "SourceConnector",
    "ConnectorRegistry",
    "ConnectorError",
    "RetryableConnectorError",
    "NonRetryableConnectorError",
    "RateLimiter",
    "FixtureConnector",
    "DuckDuckGoConnector",
    "BraveConnector",
    "SerperConnector",
    "SearXNGConnector",
    "TavilyConnector",
    "ExaConnector",
    "WikidataConnector",
    "IcecatConnector",
    "OpenProductConnector",
    "WaybackConnector",
    "target_wayback_domains",
    "build_live_connectors",
]
