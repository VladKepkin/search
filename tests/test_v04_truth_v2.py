"""Offline unit and integration tests for PTE v0.4 (Truth v2, Negative Evidence, ConflictJudge)."""
from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import jsonschema
import pytest

from pte.connectors.base import ConnectorRegistry
from pte.extract import structured as structured_mod
from pte.extract.llm import LLMExtractor
from pte.fetch import Fetcher
from pte.fingerprint import apply_negative_evidence, build_negative_evidence, extract_page_fingerprint
from pte.judge import JUDGE_SCHEMA, ConflictJudge
from pte.mcp_sampling import MCPSamplingBackend
from pte.models import (
    Candidate,
    Claim,
    Identifiers,
    Lead,
    Page,
    QueryVariant,
    ResolvedField,
    Resolution,
)
from pte.ontology import spec_index, synonym_index
from pte.pipeline import Budget, Pipeline
from pte.policy import DomainPolicy, normalize_domain
from pte.serialize import to_document
from pte.truth import Ledger, resolve_field, truth_discovery

SPECS = spec_index("tools/power_tools")
SYN = synonym_index("tools/power_tools")
SCHEMA_PATH = Path(__file__).resolve().parent.parent / "schema" / "product.schema.json"


def _page(
    url: str,
    text: str,
    html: str | None = None,
    *,
    mime: str = "text/html",
    domain: str | None = None,
) -> Page:
    dom = domain or normalize_domain(url)
    payload = html if html is not None else text
    return Page(
        url=url,
        final_url=url,
        domain=dom,
        status=200,
        mime=mime,
        text=text,
        html=html,
        fetched_at="2026-12-30T12:00:00Z",
        snapshot="sha256:" + hashlib.sha256(payload.encode("utf-8")).hexdigest(),
    )


def _claim(
    field: str,
    value: Any,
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
        snapshot="sha256:" + hashlib.sha256(f"{url}|{field}|{raw}".encode("utf-8")).hexdigest(),
        fetched_at="2026-12-30T12:00:00Z",
        independence_cluster=cluster,
    )


class _RoundConnector:
    """Offline connector returning initial leads and optional round-3 hole leads."""

    def __init__(self, initial_leads: list[Lead], hole_leads: list[Lead] | None = None):
        self.id = "fake_round"
        self.tier = "C"
        self.capabilities = {"search"}
        self.initial_leads = initial_leads
        self.hole_leads = hole_leads or []
        self._hole_sent = False

    async def search(self, query: QueryVariant) -> list[Lead]:
        if query.purpose == "hole" and self.hole_leads and not self._hole_sent:
            self._hole_sent = True
            return list(self.hole_leads)
        if query.purpose in ("anchor", "harvest"):
            return list(self.initial_leads)
        return []

    async def lookup(self, ids: Identifiers) -> list[Lead]:
        return []


def _write_local_page(tmp_path: Path, name: str, html: str) -> str:
    p = tmp_path / name
    p.write_text(html, encoding="utf-8")
    return str(p)


class _StubJSONCompleter:
    def __init__(self, response: dict[str, Any] | None):
        self._response = response
        self.calls = 0

    def available(self) -> bool:
        return True

    async def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: dict[str, Any],
        *,
        tool_name: str = "emit_json",
        tool_description: str = "Emit a JSON object matching the requested schema.",
        max_tokens: int = 1000,
    ) -> dict[str, Any] | None:
        self.calls += 1
        return self._response


# ---------------------------------------------------------------------------
# 1. Context-aware grouping (pte/truth.py)
# ---------------------------------------------------------------------------


def test_single_tier_a_page_with_two_weight_contexts_is_verified():
    c_net = _claim(
        "weight_g", 590.0, "590 g", "https://maker.example/gsr-12v-35-fc", "A",
        em=1.0, unit="g", context="net_without_battery",
    )
    c_bat = _claim(
        "weight_g", 800.0, "800 g", "https://maker.example/gsr-12v-35-fc", "A",
        em=1.0, unit="g", context="with_battery",
    )
    rf = resolve_field(SPECS["weight_g"], [c_net, c_bat], Ledger(), "tools/power_tools", {})
    assert rf.status == "verified"
    assert rf.value == 590
    assert rf.context == "net_without_battery"
    assert rf.resolution is not None
    assert rf.resolution.method == "tier_a_override"
    assert rf.resolution.margin == 1.0
    assert len(rf.candidates) == 1
    assert rf.candidates[0].value == 800
    assert rf.candidates[0].rejected_reason == "context with_battery (canonical context is net_without_battery)"


def test_three_contexts_priority_and_fallback():
    # Priority: net_without_battery > with_battery > package
    c_net = _claim(
        "weight_g", 590.0, "590 g", "https://maker.example/p", "A",
        em=1.0, unit="g", context="net_without_battery",
    )
    c_bat = _claim(
        "weight_g", 800.0, "800 g", "https://maker.example/p", "A",
        em=1.0, unit="g", context="with_battery",
    )
    c_pkg = _claim(
        "weight_g", 1500.0, "1500 g", "https://maker.example/p", "A",
        em=1.0, unit="g", context="package",
    )
    rf_all = resolve_field(SPECS["weight_g"], [c_pkg, c_bat, c_net], Ledger(), "tools/power_tools", {})
    assert rf_all.status == "verified"
    assert rf_all.value == 590
    assert rf_all.context == "net_without_battery"
    assert [c.value for c in rf_all.candidates] == [800, 1500]
    assert rf_all.candidates[0].rejected_reason == "context with_battery (canonical context is net_without_battery)"
    assert rf_all.candidates[1].rejected_reason == "context package (canonical context is net_without_battery)"

    # Fallback when net_without_battery is absent: with_battery wins over package
    rf_fb = resolve_field(SPECS["weight_g"], [c_pkg, c_bat], Ledger(), "tools/power_tools", {})
    assert rf_fb.status == "verified"
    assert rf_fb.value == 800
    assert rf_fb.context == "with_battery"
    assert len(rf_fb.candidates) == 1
    assert rf_fb.candidates[0].value == 1500
    assert rf_fb.candidates[0].rejected_reason == "context package (canonical context is with_battery)"


def test_none_context_participates_with_canonical_pool():
    c_a_net = _claim(
        "weight_g", 590.0, "590 g", "https://maker.example/p", "A",
        em=1.0, unit="g", context="net_without_battery",
    )
    c_b_none = _claim(
        "weight_g", 590.0, "0.59 kg", "https://catalog.example/p", "B",
        em=0.95, unit="g", context=None,
    )
    c_c_bat = _claim(
        "weight_g", 800.0, "800 g", "https://shop.example/p", "C",
        em=0.9, unit="g", context="with_battery",
    )
    rf = resolve_field(SPECS["weight_g"], [c_a_net, c_b_none, c_c_bat], Ledger(), "tools/power_tools", {})
    assert rf.status == "verified"
    assert rf.value == 590
    assert rf.context == "net_without_battery"
    assert rf.resolution is not None
    assert rf.resolution.independent_votes == 2
    assert rf.resolution.margin == 1.0
    assert len(rf.candidates) == 1
    assert rf.candidates[0].value == 800
    assert rf.candidates[0].rejected_reason == "context with_battery (canonical context is net_without_battery)"


def test_crh_does_not_penalize_domain_for_secondary_context():
    # Domain maker.example reports both net_without_battery (590g) and with_battery (800g)
    # on weight_g, plus agrees on voltage_v. Its CRH weight must match a domain with only 590g.
    claims_both = [
        _claim("weight_g", 590.0, "590 g", "https://maker.example/p", "A", em=1.0, unit="g", context="net_without_battery"),
        _claim("weight_g", 800.0, "800 g", "https://maker.example/p", "A", em=1.0, unit="g", context="with_battery"),
        _claim("voltage_v", 12.0, "12 V", "https://maker.example/p", "A", em=1.0, unit="V"),
        _claim("weight_g", 590.0, "590 g", "https://shop.example/p", "C", em=0.9, unit="g", context="net_without_battery"),
    ]
    claims_only_net = [
        _claim("weight_g", 590.0, "590 g", "https://maker.example/p", "A", em=1.0, unit="g", context="net_without_battery"),
        _claim("voltage_v", 12.0, "12 V", "https://maker.example/p", "A", em=1.0, unit="V"),
        _claim("weight_g", 590.0, "590 g", "https://shop.example/p", "C", em=0.9, unit="g", context="net_without_battery"),
    ]
    res_both = truth_discovery(claims_both, SPECS, Ledger(), "tools/power_tools")
    res_only_net = truth_discovery(claims_only_net, SPECS, Ledger(), "tools/power_tools")
    assert res_both["weight_g"].status == "verified"
    assert res_both["weight_g"].value == 590
    assert res_both["weight_g"].confidence == res_only_net["weight_g"].confidence
    assert res_both["weight_g"].resolution is not None
    assert res_both["weight_g"].resolution.margin == 1.0


# ---------------------------------------------------------------------------
# 2. Spec Fingerprint & Negative Evidence (pte/fingerprint.py + pte/pipeline.py)
# ---------------------------------------------------------------------------


def test_extract_page_fingerprint_and_build_negative_evidence():
    sibling_text = "\n".join([
        "Bosch GSR 12V-15",
        "Battery voltage: 12 V",
        "Max. torque (hard): 30 Nm",
        "No-load speed: 0 - 1300 rpm",
        "Weight excl. battery: 800 g",
        "Package weight: 2500 g",
        "Voltage: 99999 V",  # out of range for power_tools voltage_v
    ])
    sib_page = _page("https://maker.example/gsr-12v-15", text=sibling_text, html=f"<html><body>{sibling_text}</body></html>")
    fp = extract_page_fingerprint(sib_page, SPECS, SYN, category="tools/power_tools")
    assert fp["voltage_v"] == 12.0
    assert fp["max_torque_hard_nm"] == 30.0
    assert fp["no_load_speed_rpm"] == 1300.0
    assert fp["weight_g"] == 800.0  # net_without_battery kept; package 2500g ignored

    # Package-only weight must be skipped entirely
    pkg_only = _page(
        "https://maker.example/gsr-12v-15-pkg",
        text="Bosch GSR 12V-15\nPackage weight: 2500 g\nMax. torque (hard): 30 Nm",
    )
    fp_pkg = extract_page_fingerprint(pkg_only, SPECS, SYN, category="tools/power_tools")
    assert "weight_g" not in fp_pkg
    assert fp_pkg["max_torque_hard_nm"] == 30.0

    neg = build_negative_evidence([sib_page, pkg_only], SPECS, SYN, category="tools/power_tools")
    assert neg["max_torque_hard_nm"] == [30.0]
    assert neg["no_load_speed_rpm"] == [1300.0]
    assert neg["weight_g"] == [800.0]


def test_negative_evidence_demotes_mislabeled_retailer_page():
    # Tier A anchor for target model (GSR 12V-35 FC)
    claims = [
        _claim("voltage_v", 12.0, "12 V", "https://maker.example/fc", "A", em=1.0, unit="V"),
        _claim("max_torque_hard_nm", 35.0, "35 Nm", "https://maker.example/fc", "A", em=1.0, unit="Nm"),
        _claim("no_load_speed_rpm", 1750.0, "1750 rpm", "https://maker.example/fc", "A", em=1.0, unit="rpm"),
        _claim("weight_g", 590.0, "590 g", "https://maker.example/fc", "A", em=1.0, unit="g", context="net_without_battery"),
        # Mislabeled Tier C retailer page with target title but sibling specs
        _claim("voltage_v", 12.0, "12 V", "https://badshop.example/gsr-12v-35-fc", "C", em=0.85, unit="V"),
        _claim("max_torque_hard_nm", 30.0, "30 Nm", "https://badshop.example/gsr-12v-35-fc", "C", em=0.85, unit="Nm"),
        _claim("no_load_speed_rpm", 1300.0, "1300 rpm", "https://badshop.example/gsr-12v-35-fc", "C", em=0.85, unit="rpm"),
        _claim("weight_g", 800.0, "800 g", "https://badshop.example/gsr-12v-35-fc", "C", em=0.85, unit="g", context="net_without_battery"),
        _claim("warranty_months", 6.0, "6 months", "https://badshop.example/gsr-12v-35-fc", "C", em=0.85, unit="months"),
    ]
    neg = {
        "voltage_v": [12.0],
        "max_torque_hard_nm": [30.0],
        "no_load_speed_rpm": [1300.0],
        "weight_g": [800.0],
    }
    trace: list[str] = []
    penalized: set[str] = set()
    filtered = apply_negative_evidence(
        claims, neg, SPECS, trace, category="tools/power_tools", penalized_urls_out=penalized
    )
    assert "https://badshop.example/gsr-12v-35-fc" in penalized
    assert all(c.domain != "badshop.example" for c in filtered)
    assert any("negative_evidence: badshop.example" in msg for msg in trace)

    resolved = truth_discovery(filtered, SPECS, Ledger(), "tools/power_tools")
    assert "warranty_months" not in resolved  # bogus field does not become single_source


def test_negative_evidence_never_penalizes_tier_a_or_gtin_match():
    claims = [
        # Target anchor on maker A
        _claim("max_torque_hard_nm", 35.0, "35 Nm", "https://maker.example/fc", "A", em=1.0, unit="Nm"),
        _claim("no_load_speed_rpm", 1750.0, "1750 rpm", "https://maker.example/fc", "A", em=1.0, unit="rpm"),
        _claim("weight_g", 590.0, "590 g", "https://maker.example/fc", "A", em=1.0, unit="g", context="net_without_battery"),
        # Second Tier A page (never penalized)
        _claim("max_torque_hard_nm", 30.0, "30 Nm", "https://maker-de.example/fc", "A", em=0.85, unit="Nm"),
        _claim("no_load_speed_rpm", 1300.0, "1300 rpm", "https://maker-de.example/fc", "A", em=0.85, unit="rpm"),
        _claim("weight_g", 800.0, "800 g", "https://maker-de.example/fc", "A", em=0.85, unit="g", context="net_without_battery"),
        # Tier C page with exact GTIN/MPN match (entity_match >= 0.99, never penalized)
        _claim("max_torque_hard_nm", 30.0, "30 Nm", "https://gtin-shop.example/fc", "C", em=0.99, unit="Nm"),
        _claim("no_load_speed_rpm", 1300.0, "1300 rpm", "https://gtin-shop.example/fc", "C", em=0.99, unit="rpm"),
        _claim("weight_g", 800.0, "800 g", "https://gtin-shop.example/fc", "C", em=0.99, unit="g", context="net_without_battery"),
    ]
    neg = {
        "max_torque_hard_nm": [30.0],
        "no_load_speed_rpm": [1300.0],
        "weight_g": [800.0],
    }
    trace: list[str] = []
    filtered = apply_negative_evidence(claims, neg, SPECS, trace, category="tools/power_tools")
    assert len(filtered) == len(claims)
    assert trace == []


def test_negative_evidence_ignores_shared_family_specs_and_honest_minority():
    # Shared family spec voltage_v=12 is subtracted because anchor also has 12V.
    # Honest page matches 3 target specs and has 2 sibling typos -> 2/5 < 0.8 -> NOT penalized.
    claims = [
        _claim("voltage_v", 12.0, "12 V", "https://maker.example/fc", "A", em=1.0, unit="V"),
        _claim("max_torque_hard_nm", 35.0, "35 Nm", "https://maker.example/fc", "A", em=1.0, unit="Nm"),
        _claim("max_torque_soft_nm", 20.0, "20 Nm", "https://maker.example/fc", "A", em=1.0, unit="Nm"),
        _claim("no_load_speed_rpm", 1750.0, "1750 rpm", "https://maker.example/fc", "A", em=1.0, unit="rpm"),
        _claim("chuck_type", "hex_1_4", "1/4\" hex", "https://maker.example/fc", "A", em=1.0),
        _claim("weight_g", 590.0, "590 g", "https://maker.example/fc", "A", em=1.0, unit="g", context="net_without_battery"),
        # Honest Tier C shop with 3 right + 2 sibling mistakes
        _claim("voltage_v", 12.0, "12 V", "https://honest.example/fc", "C", em=0.85, unit="V"),
        _claim("max_torque_hard_nm", 35.0, "35 Nm", "https://honest.example/fc", "C", em=0.85, unit="Nm"),
        _claim("max_torque_soft_nm", 20.0, "20 Nm", "https://honest.example/fc", "C", em=0.85, unit="Nm"),
        _claim("no_load_speed_rpm", 1750.0, "1750 rpm", "https://honest.example/fc", "C", em=0.85, unit="rpm"),
        _claim("chuck_type", "keyless_10", "10 mm keyless", "https://honest.example/fc", "C", em=0.85),
        _claim("weight_g", 800.0, "800 g", "https://honest.example/fc", "C", em=0.85, unit="g", context="net_without_battery"),
    ]
    neg = {
        "voltage_v": [12.0],
        "max_torque_hard_nm": [30.0],
        "max_torque_soft_nm": [15.0],
        "no_load_speed_rpm": [1300.0],
        "chuck_type": ["keyless_10"],
        "weight_g": [800.0],
    }
    trace: list[str] = []
    filtered = apply_negative_evidence(claims, neg, SPECS, trace, category="tools/power_tools")
    assert len(filtered) == len(claims)
    assert trace == []

    # Shared-only neg evidence (voltage_v=12 matches anchor) -> less than 2 effective fields -> no-op
    trace2: list[str] = []
    filtered2 = apply_negative_evidence(claims, {"voltage_v": [12.0]}, SPECS, trace2, category="tools/power_tools")
    assert len(filtered2) == len(claims)
    assert trace2 == []


def test_pipeline_negative_evidence_idempotent_and_single_parse(tmp_path: Path):
    maker_html = """
    <html><head><title>Bosch GSR 12V-35 FC</title>
    <script type="application/ld+json">
    {"@type":"Product","name":"Bosch GSR 12V-35 FC","mpn":"06019H3000","gtin13":"3165140999888"}
    </script></head><body>
    <h1>Bosch GSR 12V-35 FC</h1>
    <p>Battery voltage: 12 V</p>
    <p>Max. torque (hard): 35 Nm</p>
    <p>No-load speed: 0 - 1750 rpm</p>
    <p>Weight excl. battery: 590 g</p>
    </body></html>
    """
    sibling_html = """
    <html><head><title>Bosch GSR 12V-35</title>
    <script type="application/ld+json">
    {"@type":"Product","name":"Bosch GSR 12V-35"}
    </script></head><body>
    <h1>Bosch GSR 12V-35</h1>
    <p>Battery voltage: 12 V</p>
    <p>Max. torque (hard): 30 Nm</p>
    <p>No-load speed: 0 - 1300 rpm</p>
    <p>Weight excl. battery: 800 g</p>
    </body></html>
    """
    badshop_html = """
    <html><head><title>Bosch GSR 12V-35 FC</title>
    <script type="application/ld+json">
    {"@type":"Product","name":"Bosch GSR 12V-35 FC",
     "offers":{"@type":"Offer","price":"99.00","priceCurrency":"EUR"}}
    </script></head><body>
    <h1>Bosch GSR 12V-35 FC</h1>
    <p>Battery voltage: 12 V</p>
    <p>Max. torque (hard): 30 Nm</p>
    <p>No-load speed: 0 - 1300 rpm</p>
    <p>Weight excl. battery: 800 g</p>
    <p>Warranty: 6 months</p>
    </body></html>
    """
    r3_shop_html = """
    <html><head><title>Bosch GSR 12V-35 FC</title>
    <script type="application/ld+json">
    {"@type":"Product","name":"Bosch GSR 12V-35 FC"}
    </script></head><body>
    <h1>Bosch GSR 12V-35 FC</h1>
    <p>Battery voltage: 12 V</p>
    <p>Max. torque (hard): 35 Nm</p>
    <p>Warranty: 24 months</p>
    </body></html>
    """

    url_maker = "https://maker.example/gsr-12v-35-fc"
    url_sib = "https://maker.example/gsr-12v-35"
    url_bad = "https://badshop.example/gsr-12v-35-fc"
    url_r3 = "https://goodshop.example/gsr-12v-35-fc"

    local_map = {
        url_maker: _write_local_page(tmp_path, "maker.html", maker_html),
        url_sib: _write_local_page(tmp_path, "sib.html", sibling_html),
        url_bad: _write_local_page(tmp_path, "bad.html", badshop_html),
        url_r3: _write_local_page(tmp_path, "r3.html", r3_shop_html),
    }
    conn = _RoundConnector(
        initial_leads=[
            Lead(url=url_maker, connector="fake_round", tier_hint="A"),
            Lead(url=url_sib, connector="fake_round", tier_hint="A"),
            Lead(url=url_bad, connector="fake_round", tier_hint="C"),
        ],
        hole_leads=[Lead(url=url_r3, connector="fake_round", tier_hint="C")],
    )
    policy = DomainPolicy.default().with_overrides(tier_a=["maker.example"])

    parser_calls = 0
    real_parser = structured_mod.HTMLParser

    def counting_parser(*args, **kwargs):
        nonlocal parser_calls
        parser_calls += 1
        return real_parser(*args, **kwargs)

    async def go():
        async with Fetcher(tmp_path / "cache", offline=True, local_map=local_map) as fetcher:
            pipe = Pipeline(
                ConnectorRegistry([conn]),
                fetcher,
                policy=policy,
                budget=Budget(max_rounds=3, max_llm_calls=0),
            )
            with patch.object(structured_mod, "HTMLParser", side_effect=counting_parser):
                return await pipe.run("Bosch GSR 12V-35 FC", hints={"category": "tools/power_tools"})

    out = asyncio.run(go())
    trace: list[str] = out.__dict__["_trace"]
    neg_logs = [e for e in trace if "negative_evidence: badshop.example" in e]
    assert out.meta.rounds >= 2  # R2 -> R3 executed
    assert len(neg_logs) == 1  # idempotent: not double-logged / double-penalized
    assert parser_calls <= out.meta.pages_fetched  # at most 1x HTMLParser per page
    assert all(o.get("url") != url_bad for o in out.offers)  # mislabeled offer filtered
    assert out.attributes["max_torque_hard_nm"].value == 35
    assert out.core["warranty_months"].value == 24  # badshop's 6 months dropped


# ---------------------------------------------------------------------------
# 3. LLM-Arbiter ConflictJudge (pte/judge.py + complete_json)
# ---------------------------------------------------------------------------


def test_judge_pick_candidate_verified_and_single_source():
    # Case A: Tier A or 2 independent votes -> verified, confidence >= 0.85
    c_a = _claim("warranty_months", 36.0, "36 months", "https://maker.example/p", "A", em=1.0, unit="months", span="Warranty: 36 months")
    c_c = _claim("warranty_months", 12.0, "12 months", "https://shop.example/p", "C", em=0.9, unit="months", span="Warranty: 12 months")
    rf_conflict_a = ResolvedField(
        status="conflict",
        value=None,
        unit="months",
        candidates=[
            Candidate(value=36, unit="months", score=0.55, sources=[c_a.url]),
            Candidate(value=12, unit="months", score=0.45, sources=[c_c.url]),
        ],
        resolution=Resolution(method="weighted_vote", independent_votes=1, margin=0.1),
    )
    judge_a = ConflictJudge(_StubJSONCompleter({
        "decision": "pick_candidate",
        "chosen_index": 0,
        "reason": "Manufacturer specifies 36 months warranty.",
        "confidence_adjustment": 0.4,
    }))
    res_a = asyncio.run(judge_a.adjudicate_field("Bosch GSR 12V-35 FC", SPECS["warranty_months"], rf_conflict_a, [c_a, c_c]))
    assert res_a.status == "verified"
    assert res_a.value == 36
    assert res_a.confidence >= 0.85
    assert res_a.raw == ["36 months"]
    assert len(res_a.sources) == 1 and res_a.sources[0].url == c_a.url
    assert res_a.resolution is not None
    assert res_a.resolution.method == "judge"
    assert res_a.resolution.judge_reason == "Manufacturer specifies 36 months warranty."

    # Case B: 1 vote non-Tier-A -> single_source, 0.55 <= confidence <= 0.80
    c_c1 = _claim("warranty_months", 24.0, "24 months", "https://shop1.example/p", "C", em=0.9, unit="months", span="Warranty: 24 months")
    c_c2 = _claim("warranty_months", 12.0, "12 months", "https://shop2.example/p", "C", em=0.9, unit="months", span="Warranty: 12 months")
    rf_conflict_c = ResolvedField(
        status="conflict",
        value=None,
        unit="months",
        candidates=[
            Candidate(value=24, unit="months", score=0.5, sources=[c_c1.url]),
            Candidate(value=12, unit="months", score=0.5, sources=[c_c2.url]),
        ],
        resolution=Resolution(method="weighted_vote", independent_votes=1, margin=0.0),
    )
    judge_c = ConflictJudge(_StubJSONCompleter({
        "decision": "pick_candidate",
        "chosen_index": 0,
        "reason": "Detailed warranty wording on shop1.",
        "confidence_adjustment": 0.6,
    }))
    res_c = asyncio.run(judge_c.adjudicate_field("Bosch GSR 12V-35 FC", SPECS["warranty_months"], rf_conflict_c, [c_c1, c_c2]))
    assert res_c.status == "single_source"
    assert res_c.value == 24
    assert 0.55 <= res_c.confidence <= 0.80
    assert res_c.raw == ["24 months"]
    assert res_c.resolution is not None and res_c.resolution.method == "judge"


def test_judge_abstain_invalid_index_bool_secondary_context_and_fail_open():
    c1 = _claim("weight_g", 590.0, "590 g", "https://s1.example/p", "C", unit="g", context="net_without_battery")
    c2 = _claim("weight_g", 650.0, "650 g", "https://s2.example/p", "C", unit="g", context="net_without_battery")
    c_sec = _claim("weight_g", 800.0, "800 g", "https://s3.example/p", "C", unit="g", context="with_battery")
    rf = ResolvedField(
        status="conflict",
        value=None,
        unit="g",
        candidates=[
            Candidate(value=590, unit="g", score=0.4, sources=[c1.url]),
            Candidate(value=650, unit="g", score=0.4, sources=[c2.url]),
            Candidate(
                value=800,
                unit="g",
                score=0.2,
                sources=[c_sec.url],
                rejected_reason="context with_battery (canonical context is net_without_battery)",
            ),
        ],
        resolution=Resolution(method="weighted_vote", independent_votes=1, margin=0.0),
    )
    claims = [c1, c2, c_sec]

    async def go():
        # abstain preserves conflict and saves judge_reason
        j_abs = ConflictJudge(_StubJSONCompleter({
            "decision": "abstain",
            "chosen_index": None,
            "reason": "Evidence is ambiguous.",
            "confidence_adjustment": 0.0,
        }))
        r_abs = await j_abs.adjudicate_field("Bosch GSR 12V-35 FC", SPECS["weight_g"], rf, claims)
        assert r_abs.status == "conflict"
        assert r_abs.resolution is not None and r_abs.resolution.judge_reason == "Evidence is ambiguous."

        # chosen_index=True (bool), out-of-range index 99, secondary-context index 2, and None response
        for bad_resp in (
            {"decision": "pick_candidate", "chosen_index": True, "reason": "bool", "confidence_adjustment": 0.5},
            {"decision": "pick_candidate", "chosen_index": 99, "reason": "oob", "confidence_adjustment": 0.5},
            {"decision": "pick_candidate", "chosen_index": 2, "reason": "secondary", "confidence_adjustment": 0.5},
            None,
        ):
            j = ConflictJudge(_StubJSONCompleter(bad_resp))
            r = await j.adjudicate_field("Bosch GSR 12V-35 FC", SPECS["weight_g"], rf, claims)
            assert r.status == "conflict"
            assert r.value is None

    asyncio.run(go())


def test_complete_json_with_anthropic_openai_gpt5_and_mcp_sampling():
    seen_anthropic: dict[str, Any] = {}
    seen_openai: dict[str, Any] = {}

    def anthropic_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/messages")
        seen_anthropic.update(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={
            "usage": {"input_tokens": 120, "output_tokens": 40},
            "content": [{
                "type": "tool_use",
                "name": "judge_conflict",
                "input": {
                    "decision": "pick_candidate",
                    "chosen_index": 0,
                    "reason": "Clear match",
                    "confidence_adjustment": 0.2,
                },
            }],
        })

    def openai_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/chat/completions")
        seen_openai.update(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={
            "usage": {"prompt_tokens": 150, "completion_tokens": 50},
            "choices": [{
                "message": {
                    "tool_calls": [{
                        "function": {
                            "arguments": json.dumps({
                                "decision": "abstain",
                                "chosen_index": None,
                                "reason": "Insufficient evidence",
                                "confidence_adjustment": 0.0,
                            })
                        }
                    }]
                }
            }],
        })

    async def fake_sampling(params: dict[str, Any]) -> dict[str, Any]:
        return {
            "content": {
                "type": "text",
                "text": json.dumps({
                    "decision": "pick_candidate",
                    "chosen_index": 1,
                    "reason": "MCP verdict",
                    "confidence_adjustment": 0.3,
                }),
            }
        }

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(anthropic_handler)) as c1:
            e1 = LLMExtractor(provider="anthropic", api_key="k", http_client=c1)
            res1 = await e1.complete_json("sys", "user", JUDGE_SCHEMA, tool_name="judge_conflict", max_tokens=500)
            assert res1 == {
                "decision": "pick_candidate",
                "chosen_index": 0,
                "reason": "Clear match",
                "confidence_adjustment": 0.2,
            }
            assert seen_anthropic["max_tokens"] == 500
            assert e1.usage.calls == 1

        async with httpx.AsyncClient(transport=httpx.MockTransport(openai_handler)) as c2:
            e2 = LLMExtractor(provider="openai", model="gpt-5.4-mini", api_key="k", http_client=c2)
            res2 = await e2.complete_json("sys", "user", JUDGE_SCHEMA, tool_name="judge_conflict", max_tokens=500)
            assert res2 == {
                "decision": "abstain",
                "chosen_index": None,
                "reason": "Insufficient evidence",
                "confidence_adjustment": 0.0,
            }
            assert "max_completion_tokens" in seen_openai
            assert "max_tokens" not in seen_openai
            assert "temperature" not in seen_openai
            assert e2.usage.calls == 1

        mcp = MCPSamplingBackend(fake_sampling)
        res3 = await mcp.complete_json("sys", "user", JUDGE_SCHEMA, tool_name="judge_conflict", max_tokens=400)
        assert res3 == {
            "decision": "pick_candidate",
            "chosen_index": 1,
            "reason": "MCP verdict",
            "confidence_adjustment": 0.3,
        }
        assert mcp.usage.calls == 1

    asyncio.run(go())


def test_pipeline_with_judge_resolves_conflict_validates_schema_and_protects_ledger(tmp_path: Path):
    shop1_html = """
    <html><head><title>Bosch GSR 12V-35 FC</title>
    <script type="application/ld+json">
    {"@type":"Product","name":"Bosch GSR 12V-35 FC","mpn":"06019H3000"}
    </script></head><body>
    <h1>Bosch GSR 12V-35 FC</h1>
    <p>Battery voltage: 12 V</p>
    <p>Warranty: 24 months</p>
    </body></html>
    """
    shop2_html = """
    <html><head><title>Bosch GSR 12V-35 FC</title>
    <script type="application/ld+json">
    {"@type":"Product","name":"Bosch GSR 12V-35 FC","mpn":"06019H3000"}
    </script></head><body>
    <h1>Bosch GSR 12V-35 FC</h1>
    <p>Battery voltage: 12 V</p>
    <p>Warranty: 36 months</p>
    </body></html>
    """
    u1 = "https://shop1.example/gsr-12v-35-fc"
    u2 = "https://shop2.example/gsr-12v-35-fc"
    local_map = {
        u1: _write_local_page(tmp_path, "s1.html", shop1_html),
        u2: _write_local_page(tmp_path, "s2.html", shop2_html),
    }
    conn = _RoundConnector([
        Lead(url=u1, connector="fake_round", tier_hint="C"),
        Lead(url=u2, connector="fake_round", tier_hint="C"),
    ])

    async def sampling_fn(params: dict[str, Any]) -> dict[str, Any]:
        # Always pick candidate 0 for judge calls, return empty claims for extraction
        text = params["messages"][0]["content"]["text"]
        if "judge_conflict" in text or "pick_candidate" in text:
            return {
                "content": {
                    "type": "text",
                    "text": json.dumps({
                        "decision": "pick_candidate",
                        "chosen_index": 0,
                        "reason": "Consistent standard warranty.",
                        "confidence_adjustment": 0.2,
                    }),
                }
            }
        return {"content": {"type": "text", "text": json.dumps({"is_about_target": True, "claims": []})}}

    ledger = Ledger()
    mcp_llm = MCPSamplingBackend(sampling_fn)

    async def go():
        async with Fetcher(tmp_path / "cache", offline=True, local_map=local_map) as fetcher:
            pipe = Pipeline(
                ConnectorRegistry([conn]),
                fetcher,
                ledger=ledger,
                llm=mcp_llm,
                budget=Budget(max_rounds=1, max_llm_calls=0, max_judge_calls=3),
                enable_judge=True,
            )
            return await pipe.run("Bosch GSR 12V-35 FC", hints={"category": "tools/power_tools"})

    out = asyncio.run(go())
    w_field = out.core["warranty_months"]
    assert w_field.status == "single_source"
    assert w_field.value in (24, 36)
    assert w_field.resolution is not None
    assert w_field.resolution.method == "judge"
    assert w_field.resolution.judge_reason == "Consistent standard warranty."

    # Validate serialized document against schema/product.schema.json
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    jsonschema.validate(instance=to_document(out), schema=schema)

    # Ledger must NOT be updated for judge-resolved fields (stays at prior [1.0, 1.0]), while normal fields ARE updated
    assert ledger.ab[("shop1.example", "tools/power_tools", "warranty_months")] == [1.0, 1.0]
    assert ledger.ab[("shop2.example", "tools/power_tools", "warranty_months")] == [1.0, 1.0]
    assert ("shop1.example", "tools/power_tools", "voltage_v") in ledger.ab
