"""Offline tests for v0.3 fetchers, structured JSON extractors, and PDF table extraction."""
from __future__ import annotations

import asyncio
import json
import sys
import types
from pathlib import Path
from typing import Any

import httpx
import pytest
from fpdf import FPDF

from pte.connectors.base import ConnectorRegistry
from pte.extract import pdf as pdf_mod
from pte.extract.barcode import extract_barcode, is_barcode_response
from pte.extract.icecat import extract_icecat, is_icecat_response
from pte.extract.structured import extract_structured_json, page_kind
from pte.extract.tables import extract_kv
from pte.extract.wikidata import extract_wikidata, is_wikidata_entity
from pte.fetch import (
    Fetcher,
    detect_challenge,
    domain_of,
    extract_embedded_json_text,
    needs_js_render,
    pdf_to_text,
)
from pte.guard import evidence_grounded, grounded
from pte.models import Identifiers, Lead, QueryVariant
from pte.pipeline import Budget, Pipeline

VALID_GTIN13 = "3165140844871"
VALID_GTIN14 = "03165140844871"
BAD_GTIN13 = "3165140844872"


def _run(coro):
    return asyncio.run(coro)


def _assert_ac_c4_grounded(extracted: dict[str, Any]) -> None:
    rendered = extracted.get("rendered_text", "")
    assert isinstance(rendered, str) and rendered.strip()
    raw_fields = extracted.get("raw_fields", {})
    assert raw_fields, "expected non-empty raw_fields for grounding check"
    for k, v in raw_fields.items():
        quote = f"{k}: {v}"
        assert evidence_grounded(quote, rendered), f"evidence not grounded: {quote!r} in {rendered!r}"
        assert grounded(v, quote), f"value not grounded: {v!r} in {quote!r}"


def _make_claim(prop: str, datavalue: dict[str, Any], *, rank: str = "normal", snaktype: str = "value") -> dict[str, Any]:
    mainsnak: dict[str, Any] = {"snaktype": snaktype, "property": prop}
    if snaktype == "value":
        mainsnak["datavalue"] = datavalue
    return {"rank": rank, "mainsnak": mainsnak}


def _qty_claim(prop: str, amount: str, unit_qid: str, *, rank: str = "normal") -> dict[str, Any]:
    return _make_claim(
        prop,
        {"type": "quantity", "value": {"amount": amount, "unit": f"http://www.wikidata.org/entity/{unit_qid}"}},
        rank=rank,
    )


def _str_claim(prop: str, val: str, *, rank: str = "normal", snaktype: str = "value") -> dict[str, Any]:
    return _make_claim(prop, {"type": "string", "value": val}, rank=rank, snaktype=snaktype)


def _entity_claim(prop: str, qid: str, *, rank: str = "normal", label: str | None = None) -> dict[str, Any]:
    value: dict[str, Any] = {"id": qid}
    if label is not None:
        value["label"] = label
    return _make_claim(prop, {"type": "wikibase-entityid", "value": value}, rank=rank)


def _sample_wikidata_payload() -> dict[str, Any]:
    return {
        "entities": {
            "Q12345": {
                "labels": {
                    "de": {"language": "de", "value": "Bosch GSR 12V-35 FC DE"},
                    "en": {"language": "en", "value": "Bosch GSR 12V-35 FC"},
                    "uk": {"language": "uk", "value": "Bosch GSR 12V-35 FC UK"},
                },
                "descriptions": {
                    "mul": {"language": "mul", "value": "Compact 12V brushless drill driver"},
                },
                "claims": {
                    "P3962": [
                        _str_claim("P3962", BAD_GTIN13),
                        _str_claim("P3962", VALID_GTIN14),
                    ],
                    "P528": [_str_claim("P528", "06019H3000")],
                    "P176": [_entity_claim("P176", "Q234021")],
                    "P1716": [_entity_claim("P1716", "Q99999999")],
                    "P2067": [
                        _qty_claim("P2067", "+9.99", "Q11570", rank="deprecated"),
                        _make_claim("P2067", {}, snaktype="novalue"),
                        _qty_claim("P2067", "+0.80", "Q11570", rank="normal"),
                        _qty_claim("P2067", "+0.59", "Q11570", rank="preferred"),
                    ],
                    "P2043": [_qty_claim("P2043", "+132", "Q174789")],
                    "P2049": [_qty_claim("P2049", "+5.1", "Q174728")],
                    "P2048": [_qty_claim("P2048", "+177", "Q174789")],
                    "P18": [_str_claim("P18", "Bosch GSR 12V-35 FC.jpg")],
                },
            }
        }
    }


def _sample_icecat_payload() -> dict[str, Any]:
    return {
        "data": {
            "GeneralInfo": {
                "Brand": "Bosch",
                "ProductName": "GSR 12V-35 FC",
                "Title": "Bosch GSR 12V-35 FC Professional",
                "BrandPartCode": "06019H3000",
            },
            "EAN_UPC": [VALID_GTIN14, BAD_GTIN13],
            "ImageGallery": [
                {
                    "LowPic": "https://images.icecat.biz/img/low.jpg",
                    "HighPic": "https://images.icecat.biz/img/high.jpg",
                }
            ],
            "FeaturesGroups": [
                {
                    "FeatureGroup": {"Name": {"Value": "Weight & dimensions"}},
                    "Features": [
                        {
                            "Feature": {
                                "Name": {"Value": "Weight"},
                                "Measure": {"Signs": {"Value": "kg"}},
                            },
                            "Value": "0.59",
                        },
                        {
                            "Feature": {
                                "Name": [{"Language": "DE", "Value": "Breite"}, {"Language": "EN", "Value": "Width"}],
                                "Measure": {"Signs": [{"Language": "EN", "Value": "mm"}]},
                            },
                            "Value": "51 mm",
                        },
                        {
                            "Feature": {
                                "Name": {"Value": "Length"},
                                "Measure": {"Signs": {"Value": "mm"}},
                            },
                            "Value": "132",
                        },
                        {
                            "Feature": {
                                "Name": {"Value": "Brushless motor"},
                            },
                            "Value": "Y",
                        },
                        {
                            "Feature": {
                                "Name": {"Value": "Has hammer mode"},
                            },
                            "Value": "N",
                        },
                    ],
                },
                {
                    "FeatureGroup": {"Name": [{"Language": "EN", "Value": "Packaging data"}]},
                    "Features": [
                        {
                            "Feature": {
                                "Name": {"Value": "Width"},
                                "Measure": {"Signs": {"Value": "mm"}},
                            },
                            "Value": "260",
                        },
                    ],
                },
            ],
        }
    }


def _make_pdf_bytes(build_fn) -> bytes:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=11)
    build_fn(pdf)
    return bytes(pdf.output())


class MockJSRenderer:
    def __init__(self, result: str | None):
        self.result = result
        self.calls: list[str] = []
        self.closed = False

    async def render(self, url: str, timeout: float = 20.0) -> str | None:
        self.calls.append(url)
        return self.result

    async def aclose(self) -> None:
        self.closed = True


class _FakeConnector:
    def __init__(self, cid: str, leads: list[Lead]):
        self.id = cid
        self.tier = "B"
        self.capabilities = {"search", "lookup_by_id"}
        self._leads = leads

    async def search(self, q: QueryVariant) -> list[Lead]:
        return list(self._leads)

    async def lookup(self, ids: Identifiers) -> list[Lead]:
        return list(self._leads)


# =========================================================================
# 1. Wikidata JSON extractor
# =========================================================================


def test_wikidata_is_entity():
    assert is_wikidata_entity(_sample_wikidata_payload()) is True
    assert is_wikidata_entity(_sample_icecat_payload()) is False
    assert is_wikidata_entity({"foo": "bar"}) is False
    assert is_wikidata_entity({"entities": {}}) is False
    assert is_wikidata_entity({"entities": {"Q1": {}}}) is False
    assert is_wikidata_entity(["not", "a", "dict"]) is False


def test_wikidata_extract_lang_gtin_brands_units_ranks_and_grounding():
    payload = _sample_wikidata_payload()
    res = extract_wikidata(json.dumps(payload))

    assert res["extractor"] == "wikidata_json"
    assert res["kind"] == "Product"
    assert res["identity"]["name"] == "Bosch GSR 12V-35 FC"
    assert res["identity"]["gtins"] == [VALID_GTIN13]
    assert BAD_GTIN13 not in res["identity"]["gtins"]
    assert res["identity"]["mpn"] == "06019H3000"
    assert res["identity"]["manufacturer"] == "Bosch"
    # Unknown Q99999999 must never leak as a literal brand name.
    assert res["identity"]["brand"] == "Bosch"
    assert res["identity"]["brand"] != "Q99999999"

    rf = res["raw_fields"]
    assert rf["weight"] == "0.59 kg"
    assert rf["length"] == "132 mm"
    assert rf["width"] == "5.1 cm"
    assert rf["height"] == "177 mm"

    assert len(res["images"]) == 1
    assert res["images"][0].startswith("https://commons.wikimedia.org/wiki/Special:FilePath/")
    assert "Bosch_GSR_12V-35_FC.jpg" in res["images"][0]

    assert "Description: Compact 12V brushless drill driver" in res["rendered_text"]
    _assert_ac_c4_grounded(res)


def test_wikidata_lang_priority_and_unknown_qid_brand():
    # Only de and uk -> de wins over uk
    de_payload = {
        "entities": {
            "Q2": {
                "labels": {"uk": {"value": "Назва"}, "de": {"value": "Deutscher Name"}},
                "claims": {
                    "P1716": [_entity_claim("P1716", "Q99999999")],
                    "P2067": [_qty_claim("P2067", "+590", "Q41803")],
                },
            }
        }
    }
    res_de = extract_wikidata(json.dumps(de_payload))
    assert res_de["identity"]["name"] == "Deutscher Name"
    assert "brand" not in res_de["identity"]
    assert res_de["identity"].get("brand_qid") == "Q99999999"
    assert res_de["raw_fields"]["weight"] == "590 g"
    _assert_ac_c4_grounded(res_de)

    # Only uk -> uk selected
    uk_payload = {
        "entities": {
            "Q3": {
                "labels": {"uk": {"value": "Дриль Bosch"}},
                "claims": {"P2067": [_qty_claim("P2067", "+0.59", "Q11570")]},
            }
        }
    }
    res_uk = extract_wikidata(json.dumps(uk_payload))
    assert res_uk["identity"]["name"] == "Дриль Bosch"
    _assert_ac_c4_grounded(res_uk)


# =========================================================================
# 2. Icecat JSON extractor
# =========================================================================


def test_icecat_extract_and_grounding():
    payload = _sample_icecat_payload()
    assert is_icecat_response(payload) is True
    assert is_icecat_response(_sample_wikidata_payload()) is False
    assert is_icecat_response({"hello": "world"}) is False

    res = extract_icecat(json.dumps(payload))
    assert res["extractor"] == "icecat_json"
    assert res["kind"] == "Product"
    assert res["identity"]["brand"] == "Bosch"
    assert res["identity"]["model"] == "GSR 12V-35 FC"
    assert res["identity"]["name"] == "Bosch GSR 12V-35 FC Professional"
    assert res["identity"]["mpn"] == "06019H3000"
    assert res["identity"]["gtins"] == [VALID_GTIN13]
    assert res["images"] == ["https://images.icecat.biz/img/high.jpg"]

    rf = res["raw_fields"]
    assert rf["Weight"] == "0.59 kg"
    assert rf["Width"] == "51 mm"  # no doubled "51 mm mm"
    assert rf["Length"] == "132 mm"
    assert rf["Brushless motor"] == "Yes"
    assert rf["Has hammer mode"] == "No"
    assert rf["Package Width"] == "260 mm"

    _assert_ac_c4_grounded(res)


# =========================================================================
# 3. Barcode JSON extractor
# =========================================================================


def test_barcode_openproductsfacts_and_upcitemdb_and_grounding():
    opf = {
        "status": 1,
        "code": VALID_GTIN13,
        "product": {
            "brands": "Bosch",
            "product_name": "GSR 12V-35 FC",
            "model": "GSR 12V-35 FC",
            "mpn": "06019H3000",
            "weight": "0.59 kg",
            "color": "blue",
            "image_url": "https://images.openproductsfacts.org/item.jpg",
        },
    }
    assert is_barcode_response(opf) is True
    res_opf = extract_barcode(json.dumps(opf))
    assert res_opf["extractor"] == "barcode_json"
    assert res_opf["identity"]["brand"] == "Bosch"
    assert res_opf["identity"]["gtins"] == [VALID_GTIN13]
    assert res_opf["raw_fields"]["weight"] == "0.59 kg"
    assert res_opf["images"] == ["https://images.openproductsfacts.org/item.jpg"]
    _assert_ac_c4_grounded(res_opf)

    upc = {
        "code": "OK",
        "items": [
            {
                "ean": VALID_GTIN13,
                "brand": "Bosch",
                "title": "Bosch GSR 12V-35 FC Cordless Drill",
                "model": "GSR 12V-35 FC",
                "mpn": "06019H3000",
                "weight": "0.59 kg",
                "dimension": "132 x 51 x 177 mm",
                "images": ["https://images.upcitemdb.com/drill.jpg"],
                "offers": [{"price": 179.99, "currency": "EUR", "merchant": "ShopDE", "availability": "InStock"}],
            }
        ],
    }
    assert is_barcode_response(upc) is True
    res_upc = extract_barcode(json.dumps(upc))
    assert res_upc["extractor"] == "barcode_json"
    assert res_upc["identity"]["brand"] == "Bosch"
    assert res_upc["identity"]["gtins"] == [VALID_GTIN13]
    assert res_upc["raw_fields"]["dimensions"] == "132 x 51 x 177 mm"
    assert len(res_upc["offers"]) == 1
    assert res_upc["offers"][0]["price"] == 179.99
    _assert_ac_c4_grounded(res_upc)


# =========================================================================
# 4. End-to-end JSON in Fetcher + Pipeline.run()
# =========================================================================


def test_fetcher_and_pipeline_json_end_to_end(tmp_path: Path):
    wd_file = tmp_path / "wikidata.json"
    ic_file = tmp_path / "icecat.json"
    gen_file = tmp_path / "generic.json"
    bad_file = tmp_path / "broken.json"

    wd_file.write_text(json.dumps(_sample_wikidata_payload()), encoding="utf-8")
    ic_file.write_text(json.dumps(_sample_icecat_payload()), encoding="utf-8")
    gen_file.write_text(json.dumps({"brand": "Bosch", "weight": "0.59 kg", "length": "132 mm"}), encoding="utf-8")
    bad_file.write_text("{broken json!!!", encoding="utf-8")

    wd_url = "https://www.wikidata.org/w/api.php?action=wbgetentities&ids=Q12345"
    ic_url = "https://live.icecat.biz/api/?lang=en&Brand=Bosch&ProductCode=06019H3000"
    gen_url = "https://example.org/product.json"
    bad_url = "https://example.org/broken.json"

    local_map = {
        wd_url: wd_file,
        ic_url: ic_file,
        gen_url: gen_file,
        bad_url: bad_file,
    }

    async def _scenario():
        async with Fetcher(tmp_path / "cache", offline=True, local_map=local_map) as fetcher:
            p_wd = await fetcher.fetch(wd_url)
            assert p_wd is not None
            assert p_wd.mime == "application/json"
            assert p_wd.html is None
            assert p_wd.raw_json
            st_wd = extract_structured_json(p_wd.raw_json)
            assert page_kind(p_wd.html, p_wd.text, structured=st_wd) == "product"

            p_gen = await fetcher.fetch(gen_url)
            assert p_gen is not None
            assert p_gen.mime == "application/json"
            assert p_gen.html is None
            gen_kv = extract_kv(p_gen.text)
            assert ("weight", "0.59 kg") in [(k, v) for k, v, _ in gen_kv]

            p_bad = await fetcher.fetch(bad_url)
            assert p_bad is not None
            assert p_bad.mime == "application/json"
            assert p_bad.html is None
            assert p_bad.text == ""
            assert p_bad.raw_json == "{broken json!!!"

            registry = ConnectorRegistry([
                _FakeConnector(
                    "mock_json",
                    [
                        Lead(url=wd_url, title="Wikidata GSR 12V-35 FC", connector="mock_json", tier_hint="B"),
                        Lead(url=ic_url, title="Icecat GSR 12V-35 FC", connector="mock_json", tier_hint="B"),
                    ],
                )
            ])
            pipe = Pipeline(registry, fetcher, budget=Budget(max_rounds=1))
            out, state = await pipe.run_with_state("Bosch GSR 12V-35 FC")

            assert out.core["weight_g"].status == "verified"
            assert out.core["weight_g"].value == pytest.approx(590.0)
            # Ensure no duplicate kv claims were added for structured JSON pages.
            kv_claims = [c for c in state["claims"] if c.extractor == "kv"]
            assert kv_claims == []
            ext_names = {c.extractor for c in state["claims"] if c.field == "weight_g"}
            assert ext_names == {"wikidata_json", "icecat_json"}

    _run(_scenario())


# =========================================================================
# 5. Fetcher v2
# =========================================================================


def test_domain_of_wayback():
    url = "https://web.archive.org/web/20240101id_/https://www.bosch-professional.com/p"
    assert domain_of(url) == "bosch-professional.com"


def test_detect_challenge_positive_and_negative():
    assert detect_challenge(403, "<html><body>Forbidden</body></html>") is not None
    assert (
        detect_challenge(
            503,
            "<html><title>Just a moment...</title><body>cf-browser-verification</body></html>",
        )
        == "cloudflare_challenge"
    )
    assert (
        detect_challenge(
            200,
            '<html><body><div src="https://challenges.cloudflare.com/turnstile/v0/api.js"></div></body></html>',
        )
        == "cloudflare_challenge"
    )
    # Negative test: real 2000+ char product page with g-recaptcha in footer must NOT be blocked.
    filler = "Bosch GSR 12V-35 FC compact cordless drill driver specification. " * 45
    assert len(filler) > 2000
    real_page = f"<html><body><main><p>{filler}</p></main><footer><div class='g-recaptcha'></div></footer></body></html>"
    assert detect_challenge(200, real_page) is None


def test_fetch_challenge_blocks_without_cache_or_js(tmp_path: Path):
    url = "https://protected.example.com/product"
    renderer = MockJSRenderer("<html><body>" + "spec " * 200 + "</body></html>")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            503,
            headers={"content-type": "text/html"},
            text="<html><title>Just a moment...</title><body>cf-browser-verification</body></html>",
        )

    async def _scenario():
        async with Fetcher(
            tmp_path / "cache",
            js_renderer=renderer,
            max_retries=0,
            retry_base_delay=0.0,
        ) as fetcher:
            await fetcher._client.aclose()
            fetcher._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
            page = await fetcher.fetch(url)
            assert page is None
            assert fetcher.stats["blocked"] == 1
            assert renderer.calls == []
            assert list((tmp_path / "cache" / "meta").glob("*.json")) == []
            assert list((tmp_path / "cache" / "blobs").iterdir()) == []

    _run(_scenario())


def test_fetch_retries_503_and_429(tmp_path: Path):
    # 503 -> 503 -> 200
    seq_503 = [503, 503, 200]
    idx_503 = 0

    def handler_503(request: httpx.Request) -> httpx.Response:
        nonlocal idx_503
        code = seq_503[idx_503]
        idx_503 += 1
        if code == 200:
            return httpx.Response(200, headers={"content-type": "text/html"}, text="<html><body>Weight: 0.59 kg</body></html>")
        return httpx.Response(code, headers={"content-type": "text/html"}, text="<html><body>Temporary</body></html>")

    # 429 with Retry-After: 0 -> 200
    seq_429_ok = [429, 200]
    idx_429_ok = 0

    def handler_429_ok(request: httpx.Request) -> httpx.Response:
        nonlocal idx_429_ok
        code = seq_429_ok[idx_429_ok]
        idx_429_ok += 1
        if code == 200:
            return httpx.Response(200, headers={"content-type": "text/html"}, text="<html><body>Weight: 0.59 kg</body></html>")
        return httpx.Response(429, headers={"content-type": "text/html", "Retry-After": "0"}, text="Too many requests")

    # 3x 429 with anti-bot header -> blocked == 1
    def handler_429_blocked(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            headers={"content-type": "text/html", "Retry-After": "0", "x-datadome": "protected"},
            text="<html><body>Access denied</body></html>",
        )

    async def _scenario():
        async with Fetcher(tmp_path / "c1", max_retries=2, retry_base_delay=0.0, max_retry_after=0.0) as f1:
            await f1._client.aclose()
            f1._client = httpx.AsyncClient(transport=httpx.MockTransport(handler_503))
            p = await f1.fetch("https://retry.example.com/a")
            assert p is not None
            assert f1.stats["retried"] == 2

        async with Fetcher(tmp_path / "c2", max_retries=2, retry_base_delay=0.0, max_retry_after=0.0) as f2:
            await f2._client.aclose()
            f2._client = httpx.AsyncClient(transport=httpx.MockTransport(handler_429_ok))
            p = await f2.fetch("https://retry.example.com/b")
            assert p is not None
            assert f2.stats["retried"] == 1

        async with Fetcher(tmp_path / "c3", max_retries=2, retry_base_delay=0.0, max_retry_after=0.0) as f3:
            await f3._client.aclose()
            f3._client = httpx.AsyncClient(transport=httpx.MockTransport(handler_429_blocked))
            p = await f3.fetch("https://retry.example.com/c")
            assert p is None
            assert f3.stats["blocked"] == 1
            assert f3.stats["retried"] == 2

    _run(_scenario())


def test_http_backend_fallback_to_httpx(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(sys.modules, "curl_cffi", None)
    monkeypatch.setitem(sys.modules, "curl_cffi.requests", None)

    async def _scenario():
        for backend in ("auto", "curl_cffi"):
            async with Fetcher(tmp_path / f"cache_{backend}", http_backend=backend) as fetcher:
                assert fetcher.active_http_backend == "httpx"

    _run(_scenario())


def test_needs_js_render_embedded_json_and_mock_renderer(tmp_path: Path):
    spa_shell = '<html><body><div id="__next"></div><script type="module" src="/app.js"></script></body></html>'
    assert needs_js_render(200, "text/html", spa_shell, "") is True
    assert needs_js_render(200, "text/html", spa_shell, "x" * 300) is False
    assert needs_js_render(403, "text/html", spa_shell, "") is False

    next_data = {
        "props": {
            "pageProps": {
                "product": {
                    "brand": "Bosch",
                    "weight": "0.59 kg",
                    "specs": [{"name": "Max torque", "value": "35", "unit": "Nm"}],
                },
                "similarProducts": [{"brand": "Makita", "weight": "9.99 kg"}],
            }
        }
    }
    html_with_next = f'<html><body><div id="__next"></div><script id="__NEXT_DATA__" type="application/json">{json.dumps(next_data)}</script></body></html>'
    extracted = extract_embedded_json_text(html_with_next)
    assert "weight: 0.59 kg" in extracted
    assert "Max torque: 35 Nm" in extracted
    assert "Makita" not in extracted
    assert "9.99 kg" not in extracted

    def spa_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/html"}, text=spa_shell)

    rendered_ok = "<html><body><h1>Bosch GSR 12V-35 FC</h1>" + ("<p>Weight: 0.59 kg</p>" * 30) + "</body></html>"
    rendered_challenge = "<html><title>Just a moment...</title><body>cf-browser-verification</body></html>"

    async def _scenario():
        ok_renderer = MockJSRenderer(rendered_ok)
        async with Fetcher(tmp_path / "js_ok", js_renderer=ok_renderer, max_retries=0) as f_ok:
            await f_ok._client.aclose()
            f_ok._client = httpx.AsyncClient(transport=httpx.MockTransport(spa_handler))
            page = await f_ok.fetch("https://spa.example.com/item")
            assert page is not None
            assert ok_renderer.calls == ["https://spa.example.com/item"]
            assert f_ok.stats["js_rendered"] == 1
            assert "Weight: 0.59 kg" in page.text

        blk_renderer = MockJSRenderer(rendered_challenge)
        async with Fetcher(tmp_path / "js_blk", js_renderer=blk_renderer, max_retries=0) as f_blk:
            await f_blk._client.aclose()
            f_blk._client = httpx.AsyncClient(transport=httpx.MockTransport(spa_handler))
            page = await f_blk.fetch("https://spa.example.com/blocked")
            assert page is None
            assert blk_renderer.calls == ["https://spa.example.com/blocked"]
            assert f_blk.stats["blocked"] == 1

    _run(_scenario())


# =========================================================================
# 6. PDF extractor
# =========================================================================


def test_pdf_reexport_from_fetch():
    from pte.fetch import pdf_to_text as fetch_pdf_to_text

    assert fetch_pdf_to_text is pdf_to_text


def test_pdf_2col_table_fpdf2():
    def build(pdf: FPDF):
        rows = [("Parameter", "Value"), ("Weight", "0.59 kg"), ("Length", "132 mm")]
        for k, v in rows:
            pdf.cell(60, 10, k, border=1)
            pdf.cell(60, 10, v, border=1, new_x="LMARGIN", new_y="NEXT")

    text = pdf_to_text(_make_pdf_bytes(build), engine="pdfplumber")
    assert "Weight: 0.59 kg" in text
    assert "Length: 132 mm" in text
    kv = [(k, v) for k, v, _ in extract_kv(text)]
    assert ("Weight", "0.59 kg") in kv
    assert grounded("0.59 kg", "Weight: 0.59 kg") is True


def test_pdf_3col_unit_table_fpdf2():
    def build(pdf: FPDF):
        rows = [("Parameter", "Value", "Unit"), ("Weight", "0.59", "kg"), ("Length", "132", "mm")]
        for c1, c2, c3 in rows:
            pdf.cell(50, 10, c1, border=1)
            pdf.cell(40, 10, c2, border=1)
            pdf.cell(30, 10, c3, border=1, new_x="LMARGIN", new_y="NEXT")

    text = pdf_to_text(_make_pdf_bytes(build), engine="pdfplumber")
    assert "Weight: 0.59 kg" in text
    assert "Length: 132 mm" in text
    kv = [(k, v) for k, v, _ in extract_kv(text)]
    assert ("Weight", "0.59 kg") in kv
    assert grounded("0.59 kg", "Weight: 0.59 kg") is True


def test_pdf_multicol_comparison_table_no_neighbor_leakage():
    def build(pdf: FPDF):
        rows = [
            ("Spec", "GSR 12V-35", "GSR 12V-35 FC"),
            ("Weight", "0.75 kg", "0.59 kg"),
            ("Length", "154 mm", "132 mm"),
        ]
        for c1, c2, c3 in rows:
            pdf.cell(45, 10, c1, border=1)
            pdf.cell(55, 10, c2, border=1)
            pdf.cell(55, 10, c3, border=1, new_x="LMARGIN", new_y="NEXT")

    text = pdf_to_text(_make_pdf_bytes(build), engine="pdfplumber")
    assert "| Spec | GSR 12V-35 | GSR 12V-35 FC |" in text
    assert "| Weight | 0.75 kg | 0.59 kg |" in text

    kv = extract_kv(text)
    assert all("0.75" not in v for _, v, _ in kv)

    target_row = "| Weight | 0.75 kg | 0.59 kg |"
    assert evidence_grounded(target_row, text) is True
    assert grounded("0.59 kg", target_row) is True


def test_pdf_docling_fallback_and_mock(monkeypatch: pytest.MonkeyPatch):
    def build(pdf: FPDF):
        pdf.cell(60, 10, "Weight", border=1)
        pdf.cell(60, 10, "0.59 kg", border=1, new_x="LMARGIN", new_y="NEXT")

    data = _make_pdf_bytes(build)

    # Fallback on ImportError
    monkeypatch.setattr(pdf_mod, "_DOCLING_CONVERTER", None)
    monkeypatch.setitem(sys.modules, "docling", None)
    monkeypatch.setitem(sys.modules, "docling.document_converter", None)
    fb_text = pdf_to_text(data, engine="docling")
    assert "Weight: 0.59 kg" in fb_text

    # Mock DocumentConverter via sys.modules
    class _FakeDoc:
        tables = []

        def export_to_markdown(self) -> str:
            return "Weight: 0.59 kg\nLength: 132 mm"

    class _FakeResult:
        document = _FakeDoc()

    class _FakeConverter:
        def convert(self, path: str):
            return _FakeResult()

    fake_dc_mod = types.ModuleType("docling.document_converter")
    fake_dc_mod.DocumentConverter = _FakeConverter
    fake_docling_mod = types.ModuleType("docling")
    fake_docling_mod.document_converter = fake_dc_mod

    monkeypatch.setattr(pdf_mod, "_DOCLING_CONVERTER", None)
    monkeypatch.setitem(sys.modules, "docling", fake_docling_mod)
    monkeypatch.setitem(sys.modules, "docling.document_converter", fake_dc_mod)

    mocked_text = pdf_to_text(data, engine="docling")
    assert "Weight: 0.59 kg" in mocked_text
    assert "Length: 132 mm" in mocked_text
