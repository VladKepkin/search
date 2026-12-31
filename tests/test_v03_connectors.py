"""Offline tests for v0.3 connectors, rate limiting, circuit breakers, registry, ontology, and policy."""
from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from pte.connectors import (
    ConnectorRegistry,
    DuckDuckGoConnector,
    ExaConnector,
    IcecatConnector,
    NonRetryableConnectorError,
    OpenProductConnector,
    RateLimiter,
    RetryableConnectorError,
    SearXNGConnector,
    TavilyConnector,
    WaybackConnector,
    build_live_connectors,
)
from pte.connectors.base import CircuitBreaker, dedup_leads
from pte.connectors.duckduckgo import decode_ddg_url
from pte.connectors.wayback import extract_wayback_tokens
from pte.models import Identifiers, Lead, QueryVariant
from pte.ontology import BRAND_LEXICON, brand_domains
from pte.policy import DomainPolicy
from pte.query import generate_variants


class VirtualClock:
    def __init__(self, start: float = 0.0) -> None:
        self.now = start
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    async def sleep(self, delay: float) -> None:
        if delay > 0:
            self.sleeps.append(delay)
            self.now += delay


class StubConnector:
    def __init__(
        self,
        cid: str,
        *,
        tier: str = "C",
        capabilities: set[str] | None = None,
        search_fn=None,
        lookup_fn=None,
        similar_fn=None,
    ) -> None:
        self.id = cid
        self.tier = tier
        self.capabilities = capabilities if capabilities is not None else {"search"}
        self._search_fn = search_fn
        self._lookup_fn = lookup_fn
        self._similar_fn = similar_fn
        self.search_calls: list[str] = []
        self.lookup_calls: int = 0
        self.similar_calls: list[tuple[str, int]] = []

    async def search(self, q: QueryVariant) -> list[Lead]:
        self.search_calls.append(q.text)
        if self._search_fn is None:
            return []
        return await self._search_fn(q)

    async def lookup(self, ids: Identifiers) -> list[Lead]:
        self.lookup_calls += 1
        if self._lookup_fn is None:
            return []
        return await self._lookup_fn(ids)

    async def find_similar(self, url: str, num_results: int = 5) -> list[Lead]:
        self.similar_calls.append((url, num_results))
        if self._similar_fn is None:
            return []
        return await self._similar_fn(url, num_results)


# ---------------------------------------------------------------------------
# 1. RateLimiter
# ---------------------------------------------------------------------------


def test_rate_limiter_concurrency_limit() -> None:
    async def run() -> int:
        vc = VirtualClock()
        limiter = RateLimiter(max_concurrency=2, min_interval_sec=0.0, clock=vc.clock, sleep=vc.sleep)
        active = 0
        peak = 0

        async def worker() -> None:
            nonlocal active, peak
            async with limiter.acquire():
                active += 1
                peak = max(peak, active)
                await asyncio.sleep(0.01)
                active -= 1

        await asyncio.gather(*(worker() for _ in range(6)))
        return peak

    assert asyncio.run(run()) == 2


def test_rate_limiter_min_interval_and_penalize() -> None:
    async def run() -> tuple[list[float], float]:
        vc = VirtualClock(start=10.0)
        limiter = RateLimiter(max_concurrency=4, min_interval_sec=0.5, clock=vc.clock, sleep=vc.sleep)

        async with limiter.acquire():
            pass
        async with limiter.acquire():
            pass
        async with limiter.acquire():
            pass

        limiter.penalize(2.0)
        async with limiter.acquire():
            pass
        async with limiter.acquire():
            pass
        return vc.sleeps, vc.now

    sleeps, final_now = asyncio.run(run())
    assert sleeps == pytest.approx([0.5, 0.5, 2.0, 0.5])
    assert final_now == pytest.approx(13.5)


# ---------------------------------------------------------------------------
# 2. CircuitBreaker
# ---------------------------------------------------------------------------


def test_circuit_breaker_empty_and_quiet_404_do_not_trip() -> None:
    async def run() -> None:
        vc = VirtualClock()
        empty_conn = StubConnector("empty")

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(404, json={"message": "Not found"})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            icecat = IcecatConnector(http_client=client)
            reg = ConnectorRegistry([empty_conn, icecat], clock=vc.clock, sleep=vc.sleep)
            for i in range(5):
                assert await reg.search_all([QueryVariant(text=f"q{i}")]) == []
                assert await reg.lookup_all(Identifiers(gtins=["0123456789012"])) == []

            for cid in ("empty", "icecat"):
                br = reg.breakers[cid]
                assert br.ok() is True
                assert br.total_failures == 0
                assert br.last_error is None

    asyncio.run(run())


def test_circuit_breaker_trips_after_three_real_failures() -> None:
    async def run() -> None:
        vc = VirtualClock(start=100.0)

        async def fail(_q: QueryVariant) -> list[Lead]:
            raise NonRetryableConnectorError("HTTP 500 boom", status_code=500)

        bad = StubConnector("bad", search_fn=fail)
        reg = ConnectorRegistry([bad], max_retries=0, clock=vc.clock, sleep=vc.sleep)
        br = reg.breakers["bad"]

        await reg.search_all([QueryVariant(text="q1")])
        assert br.ok() is True
        await reg.search_all([QueryVariant(text="q2")])
        assert br.ok() is True
        await reg.search_all([QueryVariant(text="q3")])
        assert br.ok() is False
        assert br.total_failures == 3
        assert br.last_error is not None and "500" in br.last_error

        # Still blocked before cooldown elapses
        await reg.search_all([QueryVariant(text="q4")])
        assert len(bad.search_calls) == 3

        # Recovers after cooldown
        vc.now += br.cooldown
        assert br.ok() is True

    asyncio.run(run())


# ---------------------------------------------------------------------------
# 3. ConnectorRegistry
# ---------------------------------------------------------------------------


def test_registry_retry_exponential_backoff_503_to_200() -> None:
    async def run() -> None:
        vc = VirtualClock()
        attempts = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal attempts
            attempts += 1
            if attempts < 3:
                return httpx.Response(503, text="Service Unavailable")
            return httpx.Response(
                200,
                json={"results": [{"url": "https://example.com/ok", "title": "OK", "content": "Spec"}]},
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            searx = SearXNGConnector(base_url="http://searx.local", http_client=client)
            reg = ConnectorRegistry(
                [searx],
                max_retries=2,
                base_backoff_sec=0.5,
                max_backoff_sec=8.0,
                clock=vc.clock,
                sleep=vc.sleep,
                jitter=lambda _lo, hi: hi,
            )
            leads = await reg.search_all([QueryVariant(text="Bosch GSR 12V-35")])

        assert attempts == 3
        assert len(leads) == 1
        assert leads[0].url == "https://example.com/ok"
        assert vc.sleeps == pytest.approx([0.5, 1.0])
        assert reg.breakers["searxng"].ok() is True

    asyncio.run(run())


def test_registry_dedups_queries_in_search_all() -> None:
    async def run() -> None:
        c = StubConnector("c1")
        reg = ConnectorRegistry([c])
        await reg.search_all(
            [
                QueryVariant(text="Bosch GSR 12V-35"),
                QueryVariant(text="  bosch gsr 12v-35  "),
                QueryVariant(text=""),
                QueryVariant(text="Makita DHP486"),
            ]
        )
        assert c.search_calls == ["Bosch GSR 12V-35", "Makita DHP486"]

    asyncio.run(run())


def test_dedup_leads_prefers_tier_title_and_snippet() -> None:
    leads = [
        Lead(url="https://example.com/p?utm_source=x", title="https://example.com/p", snippet="s", connector="c1", tier_hint="C"),
        Lead(url="https://example.com/p", title="Better Title", snippet="short", connector="c2", tier_hint="B"),
        Lead(url="https://example.com/p?fbclid=1", title="https://example.com/p", snippet="very long snippet", connector="c3", tier_hint="B"),
        Lead(url="https://example.com/p", title="Better Title", snippet="much longer snippet here", connector="c4", tier_hint="B"),
    ]
    out = dedup_leads(leads)
    assert len(out) == 1
    assert out[0].tier_hint == "B"
    assert out[0].title == "Better Title"
    assert out[0].snippet == "much longer snippet here"

    leads_tier_a = leads + [
        Lead(url="https://example.com/p", title="Official", snippet="x", connector="c5", tier_hint="A")
    ]
    out_a = dedup_leads(leads_tier_a)
    assert len(out_a) == 1
    assert out_a[0].tier_hint == "A"
    assert out_a[0].title == "Official"


def test_registry_fallback_connectors_behavior() -> None:
    async def run() -> None:
        vc = VirtualClock()

        async def ok_search(_q: QueryVariant) -> list[Lead]:
            return [Lead(url="https://primary.example/1", title="P1", connector="primary")]

        async def fail_search(_q: QueryVariant) -> list[Lead]:
            raise NonRetryableConnectorError("down", status_code=500)

        async def fb_search(_q: QueryVariant) -> list[Lead]:
            return [Lead(url="https://fallback.example/1", title="F1", connector="fallback")]

        # Primary alive -> fallback NOT called
        p_ok = StubConnector("primary", search_fn=ok_search)
        fb1 = StubConnector("fallback", search_fn=fb_search)
        reg1 = ConnectorRegistry([p_ok], fallback_connectors=[fb1], max_retries=0, clock=vc.clock, sleep=vc.sleep)
        res1 = await reg1.search_all([QueryVariant(text="item")])
        assert [l.url for l in res1] == ["https://primary.example/1"]
        assert fb1.search_calls == []

        # Primary failed with 0 leads -> fallback IS called
        p_bad = StubConnector("primary", search_fn=fail_search)
        fb2 = StubConnector("fallback", search_fn=fb_search)
        reg2 = ConnectorRegistry([p_bad], fallback_connectors=[fb2], max_retries=0, clock=vc.clock, sleep=vc.sleep)
        res2 = await reg2.search_all([QueryVariant(text="item")])
        assert [l.url for l in res2] == ["https://fallback.example/1"]
        assert fb2.search_calls == ["item"]

    asyncio.run(run())


def test_registry_find_similar_all() -> None:
    async def run() -> None:
        async def sim(_url: str, _n: int) -> list[Lead]:
            return [
                Lead(url="https://sim.example/a", title="A", connector="sim"),
                Lead(url="https://sim.example/a", title="A better title", connector="sim"),
            ]

        c_plain = StubConnector("plain", capabilities={"search"})
        c_sim = StubConnector("sim", capabilities={"search", "find_similar"}, similar_fn=sim)
        reg = ConnectorRegistry([c_plain, c_sim])
        out = await reg.find_similar_all("https://example.com/seed", num_results=7)
        assert c_sim.similar_calls == [("https://example.com/seed", 7)]
        assert c_plain.similar_calls == []
        assert len(out) == 1
        assert out[0].title == "A better title"

    asyncio.run(run())


# ---------------------------------------------------------------------------
# 4. SearXNGConnector
# ---------------------------------------------------------------------------


def test_searxng_parses_json_results() -> None:
    async def run() -> None:
        captured: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            captured.append(request)
            return httpx.Response(
                200,
                json={
                    "results": [
                        {"url": "https://bosch-professional.com/gsr", "title": "GSR 12V-35", "content": "12V drill"},
                        {"title": "Missing URL"},
                    ]
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            c = SearXNGConnector(base_url="http://searx.local/", engines="brave,ddg", http_client=client)
            leads = await c.search(QueryVariant(text="Bosch GSR 12V-35", lang="de"))

        assert len(leads) == 1
        assert leads[0].url == "https://bosch-professional.com/gsr"
        assert leads[0].title == "GSR 12V-35"
        assert leads[0].snippet == "12V drill"
        assert captured[0].url.params["format"] == "json"
        assert captured[0].url.params["engines"] == "brave,ddg"
        assert captured[0].url.params["language"] == "de"

    asyncio.run(run())


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(403, text="Forbidden"),
        httpx.Response(200, text="<html>not json</html>"),
        httpx.Response(200, json=["unexpected", "list"]),
    ],
)
def test_searxng_403_and_non_json_raise_non_retryable(response: httpx.Response) -> None:
    async def run() -> None:
        def handler(_request: httpx.Request) -> httpx.Response:
            return response

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            c = SearXNGConnector(base_url="http://searx.local", http_client=client)
            with pytest.raises(NonRetryableConnectorError):
                await c.search(QueryVariant(text="query"))

    asyncio.run(run())


# ---------------------------------------------------------------------------
# 5. TavilyConnector
# ---------------------------------------------------------------------------


def test_tavily_bearer_auth_and_site_operator_translation() -> None:
    async def run() -> None:
        captured: dict = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["url"] = str(request.url)
            captured["auth"] = request.headers.get("authorization")
            captured["body"] = json.loads(request.content.decode("utf-8"))
            return httpx.Response(
                200,
                json={"results": [{"url": "https://bosch-professional.com/p", "title": "Bosch", "content": "35 Nm"}]},
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            c = TavilyConnector(api_key="tvly-test-key", http_client=client)
            leads = await c.search(QueryVariant(text='site:bosch-professional.com "GSR 12V-35"'))

        assert captured["auth"] == "Bearer tvly-test-key"
        assert captured["body"]["include_domains"] == ["bosch-professional.com"]
        assert captured["body"]["include_answer"] is False
        assert "site:" not in captured["body"]["query"]
        assert len(leads) == 1
        assert leads[0].snippet == "35 Nm"

    asyncio.run(run())


# ---------------------------------------------------------------------------
# 6. ExaConnector
# ---------------------------------------------------------------------------


def test_exa_api_key_site_operator_and_find_similar() -> None:
    async def run() -> None:
        calls: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append(
                {
                    "url": str(request.url),
                    "key": request.headers.get("x-api-key"),
                    "body": json.loads(request.content.decode("utf-8")),
                }
            )
            return httpx.Response(
                200,
                json={"results": [{"url": "https://fluke.com/87v", "title": "Fluke 87V", "text": "DMM"}]},
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            c = ExaConnector(api_key="exa-secret", http_client=client)
            leads_search = await c.search(QueryVariant(text='site:fluke.com "Fluke 87V"'))
            leads_sim = await c.find_similar("https://fluke.com/87v", num_results=4)

        assert len(leads_search) == 1
        assert len(leads_sim) == 1
        assert calls[0]["url"] == "https://api.exa.ai/search"
        assert calls[0]["key"] == "exa-secret"
        assert calls[0]["body"]["includeDomains"] == ["fluke.com"]
        assert "site:" not in calls[0]["body"]["query"]
        assert calls[1]["url"] == "https://api.exa.ai/findSimilar"
        assert calls[1]["key"] == "exa-secret"
        assert calls[1]["body"] == {"url": "https://fluke.com/87v", "numResults": 4}

    asyncio.run(run())


# ---------------------------------------------------------------------------
# 7. IcecatConnector
# ---------------------------------------------------------------------------


def test_icecat_lookup_gtin_brand_mpn_dedups_by_icecat_id() -> None:
    async def run() -> None:
        requested: list[dict[str, str]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requested.append(dict(request.url.params))
            return httpx.Response(
                200,
                json={
                    "data": {
                        "GeneralInfo": {
                            "IcecatId": 998877,
                            "Title": "Bosch GSR 12V-35",
                            "SummaryDescription": {"ShortSummaryDescription": "Brushless drill"},
                        }
                    }
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            c = IcecatConnector(username="tester", brand="Bosch", http_client=client)
            leads = await c.lookup(Identifiers(gtins=["3165140954594"], mpn="06019H8000"))

        assert len(requested) == 2
        assert requested[0]["GTIN"] == "3165140954594"
        assert requested[1]["Brand"] == "Bosch"
        assert requested[1]["ProductCode"] == "06019H8000"
        assert len(leads) == 1
        assert leads[0].tier_hint == "B"
        assert leads[0].title == "Bosch GSR 12V-35"

    asyncio.run(run())


@pytest.mark.parametrize("status", [400, 403, 404])
def test_icecat_quietly_skips_400_403_404_without_breaker_failure(status: int) -> None:
    async def run() -> None:
        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(status, text="nope")

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            c = IcecatConnector(brand="Bosch", http_client=client)
            reg = ConnectorRegistry([c])
            leads = await reg.lookup_all(Identifiers(gtins=["3165140954594"], mpn="06019H8000"))

        assert leads == []
        assert reg.breakers["icecat"].total_failures == 0
        assert reg.breakers["icecat"].ok() is True

    asyncio.run(run())


# ---------------------------------------------------------------------------
# 8. OpenProductConnector
# ---------------------------------------------------------------------------


def test_open_product_connector_cascade_opf_off_upcitemdb() -> None:
    async def run() -> None:
        seen_hosts: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            host = request.url.host
            seen_hosts.append(host)
            if "openproductsfacts.org" in host and "111" in str(request.url):
                return httpx.Response(200, json={"status": 1, "product": {"product_name": "OPF Item", "brands": "Acme"}})
            if "openfoodfacts.org" in host and "222" in str(request.url):
                return httpx.Response(200, json={"status": 1, "product": {"product_name": "OFF Item", "brands": "FoodCo"}})
            if "upcitemdb.com" in host and "333" in str(request.url):
                return httpx.Response(200, json={"items": [{"title": "UPC Item", "description": "Trial hit"}]})
            return httpx.Response(404, json={"status": 0})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            c = OpenProductConnector(http_client=client)
            leads = await c.lookup(Identifiers(gtins=["111", "222", "333"]))

        assert [(l.title, l.tier_hint) for l in leads] == [
            ("OPF Item", "B"),
            ("OFF Item", "B"),
            ("UPC Item", "C"),
        ]
        # 111 stopped at OPF; 222 went OPF->OFF; 333 went OPF->OFF->UPCitemdb
        assert seen_hosts == [
            "world.openproductsfacts.org",
            "world.openproductsfacts.org",
            "world.openfoodfacts.org",
            "world.openproductsfacts.org",
            "world.openfoodfacts.org",
            "api.upcitemdb.com",
        ]

    asyncio.run(run())


def test_open_product_connector_upcitemdb_429_sets_exhausted_silently() -> None:
    async def run() -> None:
        upc_calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal upc_calls
            if "upcitemdb.com" in request.url.host:
                upc_calls += 1
                return httpx.Response(429, text="rate limited")
            return httpx.Response(404, json={"status": 0})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            c = OpenProductConnector(http_client=client)
            leads = await c.lookup(Identifiers(gtins=["0000000000001", "0000000000002"]))

        assert leads == []
        assert c._upcitemdb_exhausted is True
        assert upc_calls == 1

    asyncio.run(run())


# ---------------------------------------------------------------------------
# 9. DuckDuckGoConnector
# ---------------------------------------------------------------------------


def test_decode_ddg_url() -> None:
    assert (
        decode_ddg_url("//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fp%3Fa%3D1&rut=abc")
        == "https://example.com/p?a=1"
    )
    assert decode_ddg_url("https://duckduckgo.com/y.js?ad_provider=foo") is None
    assert decode_ddg_url("//duckduckgo.com/l/?uddg=https%3A%2F%2Fduckduckgo.com%2Fy.js%3Fx%3D1") is None
    assert decode_ddg_url("https://example.com/direct") == "https://example.com/direct"
    assert decode_ddg_url("") is None


def test_duckduckgo_skips_ads_and_raises_on_202_or_anomaly() -> None:
    async def run() -> None:
        html = """
        <html><body>
          <div class="result result--ad">
            <a class="result__a" href="https://ads.example/click">Ad</a>
            <a class="result__snippet">Buy now</a>
          </div>
          <div class="result">
            <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fbosch-professional.com%2Fgsr">GSR 12V-35</a>
            <a class="result__snippet">Official specs</a>
          </div>
        </body></html>
        """

        def handler_ok(_req: httpx.Request) -> httpx.Response:
            return httpx.Response(200, text=html)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler_ok)) as client:
            c = DuckDuckGoConnector(http_client=client)
            leads = await c.search(QueryVariant(text="Bosch GSR 12V-35"))
        assert len(leads) == 1
        assert leads[0].url == "https://bosch-professional.com/gsr"

        def handler_202(_req: httpx.Request) -> httpx.Response:
            return httpx.Response(202, text="challenge")

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler_202)) as client:
            c = DuckDuckGoConnector(http_client=client)
            with pytest.raises(NonRetryableConnectorError) as exc202:
                await c.search(QueryVariant(text="x"))
            assert exc202.value.status_code == 202

        def handler_anomaly(_req: httpx.Request) -> httpx.Response:
            return httpx.Response(200, text='<div class="anomaly-modal">Please solve</div>')

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler_anomaly)) as client:
            c = DuckDuckGoConnector(http_client=client)
            with pytest.raises(NonRetryableConnectorError):
                await c.search(QueryVariant(text="x"))

    asyncio.run(run())


# ---------------------------------------------------------------------------
# 10. WaybackConnector
# ---------------------------------------------------------------------------


def test_extract_wayback_tokens_skips_stop_words() -> None:
    toks = extract_wayback_tokens('site:bosch-professional.com Bosch "GSR 12V-35" specifications datasheet pdf')
    assert "specifications" not in toks
    assert "datasheet" not in toks
    assert "pdf" not in toks
    assert toks == ["gsr", "12v", "35"]

    toks_unquoted = extract_wayback_tokens("site:fluke.com Fluke 87V specifications")
    assert "specifications" not in toks_unquoted
    assert "fluke" in toks_unquoted and "87v" in toks_unquoted


def test_wayback_cdx_pattern_dedup_lookup_and_newest_ts() -> None:
    async def run() -> None:
        filters: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            filters.extend(request.url.params.get_list("filter"))
            return httpx.Response(
                200,
                json=[
                    ["timestamp", "original"],
                    ["20210101000000", "https://bosch-professional.com/gsr-12v-35"],
                    ["20240510120000", "https://bosch-professional.com/gsr-12v-35"],
                ],
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            wb = WaybackConnector(domains=["bosch-professional.com"], http_client=client)
            q = QueryVariant(text='"GSR 12V-35" specifications')
            leads1 = await wb.search(q)
            # Repeated identical query should be skipped via _seen_queries
            leads2 = await wb.search(q)
            leads_lookup = await wb.lookup(Identifiers(mpn="06019H8000", gtins=["3165140954594"]))

        assert any(r"urlkey:.*gsr[-_/.]?12v[-_/.]?35.*" in f for f in filters)
        assert len(leads1) == 1
        assert "20240510120000id_/https://bosch-professional.com/gsr-12v-35" in leads1[0].url
        assert leads2 == []
        # Two distinct keys (mpn + gtin) in lookup
        assert len(leads_lookup) == 2

    asyncio.run(run())


# ---------------------------------------------------------------------------
# 11. BRAND_LEXICON, generate_variants & DomainPolicy
# ---------------------------------------------------------------------------


def test_brand_lexicon_and_generate_variants_keep_specs_and_datasheet_in_anchor_6() -> None:
    assert "bosch-professional.com" in brand_domains("Bosch")
    assert "apple.com" in BRAND_LEXICON["apple"]["domains"]
    assert "psref.lenovo.com" in BRAND_LEXICON["lenovo"]["domains"]

    variants = generate_variants(
        brand="Bosch",
        model="GSR 12V-35",
        model_norm="GSR12V35",
        category="tools/power_tools",
        langs=["en", "de", "uk"],
        raw="Bosch GSR 12V-35",
    )
    anchor_texts = [v.text for v in variants if v.purpose == "anchor"][:6]
    assert any(t.startswith("site:bosch-professional.com ") for t in anchor_texts)
    assert '"GSR 12V-35" specifications' in anchor_texts
    assert '"GSR 12V-35" datasheet pdf' in anchor_texts


def test_domain_policy_community_and_fact_tiers() -> None:
    policy = DomainPolicy.default()
    assert policy.tier_for("apple.com") == "A"
    assert policy.tier_for("discussions.apple.com") == "D"
    assert policy.tier_for("forums.lenovo.com") == "D"
    assert policy.tier_for("openproductsfacts.org") == "B"


# ---------------------------------------------------------------------------
# 12. build_live_connectors
# ---------------------------------------------------------------------------


def test_build_live_connectors_searxng_moves_ddg_to_fallback_and_deep_includes_wayback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for var in ("SEARXNG_URL", "BRAVE_API_KEY", "SERPER_API_KEY", "TAVILY_API_KEY", "EXA_API_KEY"):
        monkeypatch.delenv(var, raising=False)

    primary, fallback = build_live_connectors(
        mode="deep",
        brand="Bosch",
        searxng_url="http://searx.local",
    )
    primary_types = [type(c) for c in primary]
    fallback_types = [type(c) for c in fallback]

    assert SearXNGConnector in primary_types
    assert DuckDuckGoConnector not in primary_types
    assert DuckDuckGoConnector in fallback_types
    assert WaybackConnector in primary_types
