"""Tests for v1.0 server RAM understanding, electronics/memory ontology, and DDG fail-fast."""
from __future__ import annotations

import asyncio
import time
from pathlib import Path

import httpx

from pte.connectors import ConnectorRegistry, DuckDuckGoConnector
from pte.fetch import Fetcher
from pte.ontology import specs_for
from pte.pipeline import Pipeline
from pte.query import understand


def test_understand_samsung_server_ram() -> None:
    h = understand("Samsung M393A4K40BB1-CRC 32GB DDR4 2400 ECC REG")
    assert h.brand == "Samsung"
    assert h.category == "electronics/memory"
    assert h.identifiers.mpn == "M393A4K40BB1-CRC"
    assert h.model == "M393A4K40BB1-CRC"
    assert not any(tok.startswith("storage_gb=") for tok in h.variant_tokens)
    assert "capacity_gb=32" in h.variant_tokens
    assert "memory_flag=ecc" in h.variant_tokens
    assert "memory_flag=reg" in h.variant_tokens


def test_understand_sk_hynix_server_ram() -> None:
    h = understand("SK Hynix HMA82GR7AFR8N-UH 16GB DDR4 2400 ECC REG")
    assert h.brand == "SK Hynix"
    assert h.category == "electronics/memory"
    assert h.identifiers.mpn == "HMA82GR7AFR8N-UH"
    assert h.model == "HMA82GR7AFR8N-UH"
    assert not any(tok.startswith("storage_gb=") for tok in h.variant_tokens)
    assert "capacity_gb=16" in h.variant_tokens


def test_electronics_memory_ontology_specs() -> None:
    keys = {spec.key for spec in specs_for("electronics/memory")}
    expected = {
        "capacity_gb",
        "memory_type",
        "form_factor",
        "speed_mts",
        "ecc",
        "registered",
        "rank",
        "cas_latency",
        "voltage_v",
    }
    missing = expected - keys
    assert not missing, f"Missing electronics/memory specs: {sorted(missing)}"


def test_pipeline_ddg_http_202_fail_fast(tmp_path: Path) -> None:
    async def run() -> None:
        call_count = 0

        def handler_202(_req: httpx.Request) -> httpx.Response:
            nonlocal call_count
            call_count += 1
            return httpx.Response(202, text="challenge")

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler_202)) as client:
            ddg = DuckDuckGoConnector(http_client=client)
            registry = ConnectorRegistry([ddg])
            fetcher = Fetcher(tmp_path, offline=True)
            pipe = Pipeline(registry, fetcher)

            t0 = time.monotonic()
            out = await pipe.run("Samsung M393A4K40BB1-CRC 32GB DDR4 2400 ECC REG", mode="fast")
            elapsed = time.monotonic() - t0

        assert elapsed < 1.0, f"Expected fail-fast < 1.0s, got {elapsed:.3f}s"
        assert call_count == 1, f"Expected single request before breaker trip, got {call_count}"
        assert not registry.breakers["duckduckgo"].ok()
        assert "duckduckgo" in registry.failed

        joined = "\n".join(out.warnings)
        assert "HTTP 202" in joined
        assert "anti-bot challenge" in joined.lower()
        assert "SEARXNG_URL" in joined
        assert "API key" in joined

    asyncio.run(run())
