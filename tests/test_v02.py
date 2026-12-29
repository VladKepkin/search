"""Unit and integration tests for PTE v0.2."""
from __future__ import annotations

import asyncio
import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest

from pte.connectors.base import ConnectorRegistry
from pte.extract import structured as structured_mod
from pte.extract.llm import LLMExtractor
from pte.extract.tables import detect_context, expand_kv_pair, split_dimensions, split_multi_context
from pte.fetch import Fetcher, normalize_url
from pte.guard import grounded
from pte.independence import assign_clusters
from pte.match import evaluate_variant_axes, extract_axis_values, variant_field_allowed
from pte.models import Anchor, Claim, EntityMatch, Identifiers, Page
from pte.normalize import normalize_value, parse_number, parse_quantity
from pte.ontology import spec_index
from pte.pipeline import Budget, Pipeline, Trace
from pte.policy import DomainPolicy, normalize_domain
from pte.truth import Ledger, resolve_field, truth_discovery

SPECS = spec_index("tools/power_tools")


def _page(
    url: str = "https://maker.example/p",
    text: str = "Bosch GSR 12V-35 FC",
    html: str | None = None,
    mime: str = "text/html",
    domain: str | None = None,
) -> Page:
    dom = domain or normalize_domain(url)
    return Page(
        url=url,
        final_url=url,
        domain=dom,
        status=200,
        mime=mime,
        text=text,
        html=html,
        fetched_at="2026-09-04T00:00:00Z",
        snapshot="sha256:" + hashlib.sha256((html or text).encode("utf-8")).hexdigest(),
    )


def _anchor(
    brand: str | None = "Bosch",
    model: str | None = "GSR 12V-35 FC",
    model_norm: str | None = "GSR12V35FC",
    variant_axes: dict[str, str] | None = None,
    category: str = "tools/power_tools",
) -> Anchor:
    return Anchor(
        brand=brand,
        model=model,
        model_normalized=model_norm,
        identifiers=Identifiers(),
        category=category,
        variant_axes=variant_axes or {},
        canonical_name=f"{brand or ''} {model or ''}".strip(),
        confidence=0.9,
    )


def _claim(
    field: str,
    value,
    raw: str,
    url: str,
    tier: str = "C",
    *,
    em: float = 0.9,
    span: str | None = None,
    unit: str | None = None,
    domain: str | None = None,
    extractor: str = "kv",
    context: str | None = None,
    cluster: str | None = None,
) -> Claim:
    return Claim(
        field=field,
        value=value,
        unit=unit,
        raw=raw,
        span=span or f"{field}: {raw}",
        context=context,
        url=url,
        domain=domain or normalize_domain(url),
        tier=tier,  # type: ignore[arg-type]
        extractor=extractor,
        extractor_confidence=0.85,
        entity_match=em,
        variant_ok=True,
        snapshot="sha256:" + "0" * 64,
        fetched_at="2026-09-04T00:00:00Z",
        independence_cluster=cluster,
    )


# ---------------------------------------------------------------------------
# 1. DomainPolicy & independence isolation
# ---------------------------------------------------------------------------

def test_policy_normalize_domain_and_compound_suffixes():
    assert normalize_domain("HTTPS://WWW.Sub.Rozetka.Com.UA:8443/p?x=1.") == "sub.rozetka.com.ua"
    assert normalize_domain("www.www.example.com.") == "example.com"
    policy = DomainPolicy.default().with_overrides(tiers={"rozetka.com.ua": "B", "com.ua": "A"})
    assert policy.tier_for("https://sub.rozetka.com.ua/item") == "B"
    # compound public suffix "com.ua" must NOT match arbitrary Ukrainian domains
    assert policy.tier_for("https://randomshop.com.ua/item") == "C"
    assert policy.owner_for("https://bt.rozetka.com.ua/item") == "rozetka"


def test_policy_from_dict_and_files(tmp_path: Path):
    pol_dict = DomainPolicy.from_dict({
        "default_tier": "D",
        "tiers": {"maker.example": "A"},
        "tier_b": ["catalog.example"],
        "owner_groups": {"grp1": ["a.example", "b.example"]},
    })
    assert pol_dict.tier_for("maker.example") == "A"
    assert pol_dict.tier_for("catalog.example") == "B"
    assert pol_dict.tier_for("unknown.example") == "D"
    assert pol_dict.owner_for("a.example") == pol_dict.owner_for("b.example") == "grp1"

    jpath = tmp_path / "policy.json"
    jpath.write_text(json.dumps({"tiers": {"j.example": "A"}, "owners": {"o1.example": "g", "o2.example": "g"}}))
    jp = DomainPolicy.from_file(jpath)
    assert jp.tier_for("j.example") == "A"
    assert jp.owner_for("o1.example") == "g"

    tpath = tmp_path / "policy.toml"
    tpath.write_text('default_tier = "C"\n[tiers]\n"t.example" = "B"\n[owners]\n"x.example" = "grpX"\n')
    tp = DomainPolicy.from_file(tpath)
    assert tp.tier_for("t.example") == "B"
    assert tp.owner_for("x.example") == "grpX"


def test_policy_isolation_between_pipelines_and_clusters(tmp_path: Path):
    reg = ConnectorRegistry([])
    f1 = Fetcher(tmp_path / "c1", offline=True)
    f2 = Fetcher(tmp_path / "c2", offline=True)
    p1 = Pipeline(reg, f1, policy=DomainPolicy.default().with_overrides(tier_a=["shop.example"], owners={"s1.example": "same", "s2.example": "same"}))
    p2 = Pipeline(reg, f2, policy=DomainPolicy.default())
    assert p1.policy.tier_for("shop.example") == "A"
    assert p2.policy.tier_for("shop.example") == "C"

    c1 = _claim("voltage_v", 12.0, "12 V", "https://s1.example/p")
    c2 = _claim("voltage_v", 12.0, "12 V", "https://s2.example/p")
    cl_same = assign_clusters([c1, c2], policy=p1.policy)
    cl_sep = assign_clusters([c1, c2], policy=p2.policy)
    assert len(set(cl_same.values())) == 1
    assert len(set(cl_sep.values())) == 2


# ---------------------------------------------------------------------------
# 2. match.py variant axes
# ---------------------------------------------------------------------------

def test_variant_colors_multilang_and_masking():
    assert extract_axis_values("color", "iPhone 15 Pro Rose Gold") == {"rose_gold"}
    assert "gold" not in extract_axis_values("color", "Rose Gold edition")
    assert extract_axis_values("color", "Чорний корпус / Schwarz") == {"black"}
    assert extract_axis_values("color", "Black & Decker drill", exclude_brand="Black & Decker") == set()
    assert extract_axis_values("color", "Black & Decker Blue") == {"blue"}


def test_variant_storage_extraction():
    assert extract_axis_values("storage_gb", "Smartphone 16/512 GB") == {"512"}
    assert extract_axis_values("storage_gb", "Laptop 1TB SSD") == {"1024"}
    assert extract_axis_values("storage_gb", "RAM 16 GB") == set()
    assert extract_axis_values("storage_gb", "Phone 256", allow_bare_storage=False) == set()
    assert extract_axis_values("storage_gb", "Phone 256", allow_bare_storage=True) == {"256"}


def test_variant_kit_and_battery_capacity():
    assert extract_axis_values("kit", "Weight excl. battery: 0.59 kg") == set()
    assert extract_axis_values("kit", "Bosch GSR 12V-35 FC 2x2.0Ah") == {"kit"}
    assert extract_axis_values("kit", "Bosch GSR 12V-35 FC solo L-BOXX") == {"solo", "l-boxx"}

    # l-boxx target does not conflict with solo
    p_lboxx = _page(text="Bosch GSR 12V-35 FC solo in L-BOXX")
    ok, v, mult, _ = evaluate_variant_axes(p_lboxx, _anchor(variant_axes={"kit": "l-boxx"}))
    assert v["kit"] == "exact" and ok and mult == 1.0

    # battery_capacity_ah conflicts with solo in head
    p_solo = _page(text="Bosch GSR 12V-35 FC Solo bare tool")
    ok, v, mult, _ = evaluate_variant_axes(p_solo, _anchor(variant_axes={"battery_capacity_ah": "2"}))
    assert v["battery_capacity_ah"] == "conflict_head" and not ok and mult < 1.0


def test_variant_region_ignores_prepositions():
    assert extract_axis_values("region", "Available in US stores soon") == set()
    assert extract_axis_values("region", "iPhone 15 Pro (EU)") == {"eu"}
    assert extract_axis_values("region", "iPhone 15 Pro LL/A") == {"us"}


def test_variant_three_zone_verdicts_and_field_allowed():
    a = _anchor(variant_axes={"color": "black"})
    p_exact = _page(text="iPhone 15 Pro Black\nFull specs below")
    ok, v, mult, _ = evaluate_variant_axes(p_exact, a, title="iPhone 15 Pro Black")
    assert ok and v["color"] == "exact" and mult == 1.0

    p_head_conflict = _page(text="iPhone 15 Pro White\nDetails")
    ok, v, mult, _ = evaluate_variant_axes(p_head_conflict, a, title="iPhone 15 Pro White")
    assert not ok and v["color"] == "conflict_head" and mult == 0.75

    p_body_conflict = _page(text="iPhone 15 Pro\n" + ("word " * 160) + "Available in white")
    ok, v, mult, _ = evaluate_variant_axes(p_body_conflict, a, title="iPhone 15 Pro")
    assert not ok and v["color"] == "conflict_body" and mult == 0.85

    p_multi = _page(text="iPhone 15 Pro Black / White")
    ok, v, mult, _ = evaluate_variant_axes(p_multi, a, title="iPhone 15 Pro Black / White")
    assert not ok and v["color"] == "multi" and mult == 1.0

    p_absent = _page(text="Bosch GSR 12V-35 FC technical datasheet", mime="application/pdf")
    ok, v, mult, _ = evaluate_variant_axes(p_absent, a, tier="A")
    assert not ok and v["color"] == "absent" and mult == 1.0

    m_exact = EntityMatch(score=0.9, variant_ok=True, axes_verdict={"color": "exact"})
    m_conf = EntityMatch(score=0.7, variant_ok=False, axes_verdict={"color": "conflict_body"})
    assert variant_field_allowed("color", m_exact, a) is True
    assert variant_field_allowed("color", m_conf, a) is False


# ---------------------------------------------------------------------------
# 3. LLMExtractor & grounding gate in Pipeline.harvest
# ---------------------------------------------------------------------------

def test_llm_autodetect_never_activates_ollama(monkeypatch):
    for k in ("PTE_LLM_PROVIDER", "PTE_LLM_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    llm = LLMExtractor()
    assert llm.provider is None and not llm.available()

    llm_ollama = LLMExtractor(provider="ollama")
    assert llm_ollama.provider == "ollama" and llm_ollama.available()

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    llm_oa = LLMExtractor()
    assert llm_oa.provider == "openai" and llm_oa.available()


def test_llm_anthropic_and_openai_mock_transport():
    def anthropic_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/messages")
        return httpx.Response(200, json={
            "usage": {"input_tokens": 1000, "output_tokens": 200},
            "content": [{
                "type": "tool_use",
                "name": "emit_claims",
                "input": {
                    "is_about_target": True,
                    "claims": [{"field": "voltage_v", "raw": "12 V", "evidence": "Battery voltage: 12 V"}],
                },
            }],
        })

    def openai_json_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/chat/completions")
        return httpx.Response(200, json={
            "usage": {"prompt_tokens": 1000, "completion_tokens": 100},
            "choices": [{
                "message": {
                    "content": '```json\n{"is_about_target": true, "claims": [{"field": "weight_g", "raw": "0.59 kg", "evidence": "Weight: 0.59 kg"}]}\n```'
                }
            }],
        })

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(anthropic_handler)) as c1:
            e1 = LLMExtractor(provider="anthropic", api_key="k", http_client=c1)
            about, claims = await e1.extract("Battery voltage: 12 V", "Bosch GSR 12V-35 FC", [SPECS["voltage_v"]])
            assert about and len(claims) == 1 and claims[0]["raw"] == "12 V"
            assert e1.usage.calls == 1 and e1.usage.cost_usd > 0

        async with httpx.AsyncClient(transport=httpx.MockTransport(openai_json_handler)) as c2:
            e2 = LLMExtractor(provider="openai", api_key="k", http_client=c2)
            about, claims = await e2.extract("Weight: 0.59 kg", "Bosch GSR 12V-35 FC", [SPECS["weight_g"]])
            assert about and len(claims) == 1 and claims[0]["field"] == "weight_g"
            assert e2.usage.calls == 1 and e2.usage.cost_usd > 0

    asyncio.run(go())


def test_llm_fail_open_on_500_and_timeout():
    def err_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="boom")

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timeout", request=request)

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(err_handler)) as c1:
            e1 = LLMExtractor(provider="openai", api_key="k", http_client=c1)
            assert await e1.extract("text", "target", [SPECS["voltage_v"]]) == (True, [])
            assert e1.usage.errors == 1

        async with httpx.AsyncClient(transport=httpx.MockTransport(timeout_handler)) as c2:
            e2 = LLMExtractor(provider="anthropic", api_key="k", http_client=c2)
            assert await e2.extract("text", "target", [SPECS["voltage_v"]]) == (True, [])
            assert e2.usage.errors == 1

    asyncio.run(go())


def test_harvest_rejects_ungrounded_llm_evidence(tmp_path: Path):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={
            "usage": {"prompt_tokens": 200, "completion_tokens": 50},
            "choices": [{
                "message": {
                    "tool_calls": [{
                        "function": {
                            "arguments": json.dumps({
                                "is_about_target": True,
                                "claims": [
                                    {"field": "voltage_v", "raw": "12 V", "evidence": "Operating voltage is 12 V."},
                                    {"field": "max_torque_hard_nm", "raw": "99 Nm", "evidence": "Hallucinated line 99 Nm"},
                                ],
                            })
                        }
                    }]
                }
            }],
        })

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            llm = LLMExtractor(provider="openai", api_key="k", http_client=client)
            policy = DomainPolicy.default().with_overrides(tier_a=["maker.example"])
            pipe = Pipeline(ConnectorRegistry([]), Fetcher(tmp_path / "c", offline=True), llm=llm, policy=policy)
            text = "Bosch GSR 12V-35 FC Professional drill driver. Operating voltage is 12 V. Compact brushless body."
            p = _page("https://maker.example/p", text=text)
            trace = Trace()
            claims, _, _ = await pipe.harvest(_anchor(), [p], {}, trace)
            fields = {c.field for c in claims}
            assert "voltage_v" in fields
            assert "max_torque_hard_nm" not in fields
            assert any("evidence not grounded" in e for e in trace.events)

    asyncio.run(go())


# ---------------------------------------------------------------------------
# 4. truth.py
# ---------------------------------------------------------------------------

def test_truth_single_page_multiple_extractors_not_copy_chain():
    c_jsonld = _claim("max_torque_hard_nm", 30.0, "30 Nm", "https://shop.example/p", "C", extractor="jsonld")
    c_kv = _claim("max_torque_hard_nm", 30.0, "30 Nm", "https://shop.example/p", "C", extractor="kv")
    c_a = _claim("max_torque_hard_nm", 35.0, "35 Nm", "https://maker.example/p", "A", em=1.0)
    rf = truth_discovery([c_jsonld, c_kv, c_a], SPECS, Ledger(), "tools/power_tools")["max_torque_hard_nm"]
    assert rf.status == "verified" and rf.value == 35
    assert "copy-chain" not in (rf.candidates[0].rejected_reason or "")


def test_truth_deterministic_order_and_conflict_raw_empty():
    # weight_g has tolerance=0.03 so 590 and 600 are equivalent; Tier A (590) must win regardless of input order
    c_low = _claim("weight_g", 600.0, "0.60 kg", "https://z-shop.example/p", "C", em=0.8)
    c_high = _claim("weight_g", 590.0, "0.59 kg", "https://maker.example/p", "A", em=1.0)
    rf1 = truth_discovery([c_low, c_high], SPECS, Ledger(), "tools/power_tools")["weight_g"]
    rf2 = truth_discovery([c_high, c_low], SPECS, Ledger(), "tools/power_tools")["weight_g"]
    assert rf1.value == rf2.value == 590

    x1 = _claim("warranty_months", 24.0, "24 months", "https://s1.example/p", "C")
    x2 = _claim("warranty_months", 36.0, "36 months", "https://s2.example/p", "C")
    rfc = truth_discovery([x1, x2], SPECS, Ledger(), "tools/power_tools")["warranty_months"]
    assert rfc.status == "conflict" and rfc.value is None and rfc.raw == []


def test_truth_tier_a_two_contexts_same_url_not_conflict():
    c_net = _claim("weight_g", 590.0, "0.59 kg", "https://maker.example/p", "A", em=1.0, context="net_without_battery")
    c_gross = _claim("weight_g", 800.0, "0.80 kg", "https://maker.example/p", "A", em=1.0, context="with_battery")
    c_b = _claim("weight_g", 590.0, "0.59 kg", "https://icecat.example/p", "B", em=0.9, context="net_without_battery")
    c_c = _claim("weight_g", 590.0, "0.59 kg", "https://shop-b.example/p", "C", em=0.9, context="net_without_battery")
    rf = resolve_field(SPECS["weight_g"], [c_net, c_gross, c_b, c_c], Ledger(), "tools/power_tools", {})
    assert rf.status == "verified" and rf.value == 590


# ---------------------------------------------------------------------------
# 5. fetch.py binary cache v2
# ---------------------------------------------------------------------------

def test_fetch_cache_v2_dedup_and_no_tmp_files(tmp_path: Path):
    f = Fetcher(tmp_path / "cache", offline=False)
    body = b"<html><body>Hello PTE v2</body></html>"
    d1 = f._write_cache(normalize_url("https://a.example/1"), "https://a.example/1", 200, "text/html", body)
    d2 = f._write_cache(normalize_url("https://b.example/2"), "https://b.example/2", 200, "text/html", body)
    assert d1 == d2
    assert f.stats["blob_dedup_hits"] == 1
    assert list((tmp_path / "cache" / "blobs").iterdir()) == [tmp_path / "cache" / "blobs" / d1]
    assert not list((tmp_path / "cache").rglob("*.tmp"))


def test_fetch_cache_ttl_online_vs_offline_and_none(tmp_path: Path):
    old_ts = (datetime.now(timezone.utc) - timedelta(days=10)).isoformat()
    f_online = Fetcher(tmp_path / "cache", offline=False, cache_ttl=3600)
    f_online._write_cache("https://a.example/p", "https://a.example/p", 200, "text/html", b"old", fetched_at=old_ts)
    assert f_online._read_cache("https://a.example/p") is None
    assert f_online.stats["cache_expired"] == 1

    f_offline = Fetcher(tmp_path / "cache", offline=True, cache_ttl=3600)
    assert f_offline._read_cache("https://a.example/p") is not None

    f_inf = Fetcher(tmp_path / "cache", offline=False, cache_ttl=None)
    assert f_inf._read_cache("https://a.example/p") is not None


def test_fetch_legacy_v1_migration_and_corruption_handling(tmp_path: Path):
    cache = tmp_path / "cache"
    f = Fetcher(cache, offline=True)
    url = "https://legacy.example/p"
    lp = f._legacy_cache_path(url)
    payload = b"<html><body>Legacy</body></html>"
    lp.write_text(json.dumps({"final_url": url, "status": 200, "mime": "text/html", "data": payload.hex()}))

    got = f._read_cache(url)
    assert got is not None and got[1] == payload
    assert not lp.exists() and f._meta_path(url).exists()

    # Path traversal digest -> cache miss
    bad_url = "https://bad.example/p"
    f._meta_path(bad_url).write_text(json.dumps({
        "version": 2, "url": bad_url, "final_url": bad_url, "status": 200, "mime": "text/html", "sha256": "../../etc/passwd"
    }))
    assert f._read_cache(bad_url) is None


# ---------------------------------------------------------------------------
# 6. structured.py HTMLParser count
# ---------------------------------------------------------------------------

def test_structured_single_parse_per_page(tmp_path: Path):
    html = (
        '<html><head><title>Bosch GSR 12V-35 FC</title>'
        '<script type="application/ld+json">{"@type":"Product","name":"Bosch GSR 12V-35 FC"}</script>'
        '</head><body><p>Voltage: 12 V</p></body></html>'
    )
    calls = 0
    real_parser = structured_mod.HTMLParser

    def counting_parser(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real_parser(*args, **kwargs)

    with patch.object(structured_mod, "HTMLParser", side_effect=counting_parser):
        st = structured_mod.extract_structured(html)
        assert calls == 1
        assert structured_mod.page_kind(html, "Bosch GSR 12V-35 FC", structured=st) == "product"
        assert calls == 1

    calls = 0
    pages = [
        _page("https://maker.example/1", text="Bosch GSR 12V-35 FC\nVoltage: 12 V", html=html),
        _page("https://shop.example/2", text="Bosch GSR 12V-35 FC\nWeight: 0.59 kg", html=html.replace("12 V", "0.59 kg")),
    ]

    async def go():
        pipe = Pipeline(ConnectorRegistry([]), Fetcher(tmp_path / "c", offline=True))
        cache: dict = {}
        with patch.object(structured_mod, "HTMLParser", side_effect=counting_parser):
            await pipe.harvest(_anchor(), pages, {}, Trace(), structured_cache=cache)
            await pipe.harvest(_anchor(), pages, {}, Trace(), structured_cache=cache)

    asyncio.run(go())
    assert calls <= len(pages)


# ---------------------------------------------------------------------------
# 7. tables.py & normalize.py
# ---------------------------------------------------------------------------

def test_split_dimensions_cases():
    assert split_dimensions("Dimensions (L×W×H)", "132 x 51 x 177 mm") == [
        ("length", "132 mm", None), ("width", "51 mm", None), ("height", "177 mm", None)
    ]
    assert split_dimensions("Dimensions", "13.2 × 5.1 × 17.7 cm") == [
        ("length", "13.2 cm", None), ("width", "5.1 cm", None), ("height", "17.7 cm", None)
    ]
    assert split_dimensions("Габарити (ДхШхВ)", "132х51х177 мм") == [
        ("length", "132 мм", None), ("width", "51 мм", None), ("height", "177 мм", None)
    ]
    assert split_dimensions("Size (W x H x D)", "51 x 177 x 132 mm") == [
        ("width", "51 mm", None), ("height", "177 mm", None), ("length", "132 mm", None)
    ]
    assert split_dimensions("Dimensions (mm)", "132 x 51 x 177") == [
        ("length", "132 mm", None), ("width", "51 mm", None), ("height", "177 mm", None)
    ]
    # No unit anywhere -> do not split
    assert len(split_dimensions("Dimensions", "132 x 51 x 177")) == 1
    pkg = split_dimensions("Package dimensions", "200 x 150 x 100 mm")
    assert all(ctx == "package" for _, _, ctx in pkg)


def test_split_multi_context_and_no_false_positives():
    res = split_multi_context("Weight", "0,59 (excl. battery) / 0,8 (with battery) kg")
    assert len(res) == 2
    assert res[0][2] == "net_without_battery" and "0,59" in res[0][1] and "kg" in res[0][1]
    assert res[1][2] == "with_battery" and "0,8" in res[1][1] and "kg" in res[1][1]
    assert detect_context("Ethernet port") is None
    assert detect_context("Magnet holder") is None
    assert len(expand_kv_pair("Max. torque (hard/soft)", "35 / 20 Nm", "Max. torque (hard/soft): 35 / 20 Nm")) == 2


def test_parse_quantity_and_number_regressions():
    spd = SPECS["no_load_speed_rpm"]
    assert parse_quantity("0 – 460 / 0 – 1,750 rpm", spd) == (1750.0, "rpm")
    assert parse_quantity("0 – 1,750 / 0 – 460 rpm", spd) == (1750.0, "rpm")
    assert parse_quantity("0 - 1750 min⁻¹", spd) == (1750.0, "rpm")
    assert parse_quantity("0 -1750 rpm", spd) == (1750.0, "rpm")
    assert parse_quantity("0–460 / 0–1750 об/хв", spd) == (1750.0, "rpm")
    assert parse_number("0,590") == pytest.approx(0.59)
    assert normalize_value("12 months (36 months with registration)", SPECS["warranty_months"]) == (12.0, "months")


# ---------------------------------------------------------------------------
# 8. guard.py grounded()
# ---------------------------------------------------------------------------

def test_grounded_positive_and_anti_fabrication():
    assert grounded("0.59 kg", "Weight excl. battery: 0.59 kg")
    assert grounded("35 Nm", "Max. torque (hard/soft): 35 / 20 Nm")
    assert grounded('5.2"', 'Size: 5.2" screen')
    assert not grounded("51 mm", "Length: 1510 mm")
    assert not grounded("35 Nm", "Max torque: 135 Nm")
    assert not grounded("132 m", "Length: 132 mm")
    assert not grounded("13 cm", "Length: 13.2 cm")
    assert not grounded('5.2"', "Length: 5.2 cm")
