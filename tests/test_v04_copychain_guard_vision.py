"""Offline unit & integration tests for PTE v0.4:
1) Copy-chain detection (Level 3 page spec-text Jaccard + MinHash pre-filter).
2) Physical & cross-field invariants + truth_discovery constraints_checked + schema validation.
3) Optional barcode recovery from product images (fail-safe, zxingcpp mock, pyzbar fallback, offline Fetcher, deep mode).
"""
from __future__ import annotations

import asyncio
import io
import json
import struct
import sys
import types
import zlib
from pathlib import Path

import jsonschema
import pytest

from pte.connectors.base import ConnectorRegistry
from pte.extract import barcode_image
from pte.fetch import Fetcher
from pte.guard import cross_field
from pte.independence import assign_clusters
from pte.models import (
    Claim,
    Identifiers,
    Lead,
    Output,
    QueryVariant,
    Resolution,
    ResolvedField,
    RunMeta,
    SourceRef,
)
from pte.ontology import spec_index
from pte.pipeline import Budget, Pipeline
from pte.policy import DomainPolicy
from pte.serialize import to_document
from pte.truth import Ledger, truth_discovery

SCHEMA_PATH = Path(__file__).resolve().parent.parent / "schema" / "product.schema.json"
VALID_EAN13 = "3165140876643"
INVALID_EAN13 = "3165140876644"
VALID_UPCA = "012345678905"
VALID_UPCA_AS_EAN13 = "0012345678905"
VALID_GS1_AI01 = "(01)04006381333931"
VALID_GS1_AS_EAN13 = "4006381333931"
NOW = "2026-09-01T12:00:00+00:00"
SNAP_A = "sha256:" + "a" * 64
SNAP_B = "sha256:" + "b" * 64


def _make_claim(
    field: str,
    value,
    raw: str,
    domain: str,
    *,
    url: str | None = None,
    tier: str = "C",
    span: str | None = None,
    unit: str | None = None,
    context: str | None = None,
    extractor: str = "kv",
    entity_match: float = 0.95,
    snapshot: str = SNAP_A,
) -> Claim:
    u = url or f"https://{domain}/product/1"
    return Claim(
        field=field,
        value=value,
        unit=unit,
        raw=raw,
        span=span if span is not None else f"{field}: {raw}",
        context=context,
        url=u,
        domain=domain,
        tier=tier,  # type: ignore[arg-type]
        extractor=extractor,
        extractor_confidence=0.9,
        entity_match=entity_match,
        variant_ok=True,
        snapshot=snapshot,
        fetched_at=NOW,
    )


def _make_rf(
    value,
    domain: str,
    *,
    unit: str | None = None,
    status: str = "verified",
    confidence: float = 0.92,
    tier: str = "A",
    raw: list[str] | None = None,
    url: str | None = None,
    snapshot: str = SNAP_A,
) -> ResolvedField:
    u = url or f"https://{domain}/p"
    return ResolvedField(
        value=value,
        unit=unit,
        raw=raw if raw is not None else [str(value)],
        status=status,  # type: ignore[arg-type]
        confidence=confidence,
        sources=[
            SourceRef(
                url=u,
                tier=tier,  # type: ignore[arg-type]
                snippet=f"{value} {unit or ''}".strip(),
                fetched_at=NOW,
                snapshot=snapshot,
            )
        ],
        resolution=Resolution(method="weighted_vote", independent_votes=2, margin=1.0),
    )


def _png_1x1_bytes() -> bytes:
    """Create a real 1x1 RGB PNG image using PIL if installed, else pure struct/zlib."""
    try:
        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", (1, 1), color=(255, 255, 255)).save(buf, format="PNG")
        return buf.getvalue()
    except ImportError:
        def _chunk(ctype: bytes, data: bytes) -> bytes:
            crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
            return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

        ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
        idat = zlib.compress(b"\x00\xff\xff\xff")
        return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def _shared_spec_text(price: str, domain: str) -> str:
    return "\n".join([
        f"Visit https://{domain}/buy for ordering details",
        f"Price: {price}",
        "Add to cart",
        "Free shipping",
        "Motor design: Brushless high-efficiency cordless drivetrain with electronic cell protection",
        "Voltage: 12 V",
        "Max torque hard: 35 Nm",
        "Max torque soft: 20 Nm",
        "No-load speed first gear: 460 rpm",
        "No-load speed second gear: 1750 rpm",
        "Chuck clamping range: 10 mm FlexiClick magnetic interface",
        "Weight without battery: 0.75 kg",
        "Compact head length allows overhead drilling in tight wooden cabinetry spaces.",
        "Integrated LED ring illuminates dark corners while driving stainless steel screws.",
    ])


def _distinct_spec_text(seed_word: str, topic: str) -> str:
    return "\n".join([
        f"Overview: {seed_word} {topic} engineered specifically for workshop assembly lines",
        "Voltage: 12 V",
        "Max torque hard: 35 Nm",
        f"Housing architecture: {seed_word} reinforced magnesium gearbox with sealed bearings",
        f"Thermal management: {topic} dual-channel intake vents reduce continuous load heat",
        f"Ergonomics: {seed_word} micro-textured elastomer handle balances forward wrist inertia",
        f"Safety electronics: {topic} instant clutch cut-off protects delicate hardwood fasteners",
        f"Compatibility note: {seed_word} mounts directly onto modular drawer organizer trays",
    ])


def _validate_schema(doc: dict) -> None:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator(schema).validate(doc)


# ---------------------------------------------------------------------------
# 1. Copy-Chain Detection (pte/independence.py)
# ---------------------------------------------------------------------------


def test_copy_chain_sparse_claims_detected_via_page_texts():
    u1, u2 = "https://alpha-shop.example/gsr", "https://beta-shop.example/gsr"
    claims = [
        _make_claim("voltage_v", 12.0, "12 V", "alpha-shop.example", url=u1, unit="V"),
        _make_claim("max_torque_hard_nm", 35.0, "35 Nm", "alpha-shop.example", url=u1, unit="Nm"),
        _make_claim("voltage_v", 12.0, "12 V", "beta-shop.example", url=u2, unit="V"),
        _make_claim("max_torque_hard_nm", 35.0, "35 Nm", "beta-shop.example", url=u2, unit="Nm"),
    ]
    page_texts = {
        u1: _shared_spec_text("5999 UAH", "alpha-shop.example"),
        u2: _shared_spec_text("6499 UAH", "beta-shop.example"),
    }
    clusters = assign_clusters(claims, page_texts=page_texts)
    assert clusters[u1] == clusters[u2]
    assert len(set(clusters.values())) == 1


def test_copy_chain_independent_pages_not_merged():
    u1, u2 = "https://indep-one.example/gsr", "https://indep-two.example/gsr"
    claims = [
        _make_claim("voltage_v", 12.0, "12 V", "indep-one.example", url=u1, unit="V"),
        _make_claim("max_torque_hard_nm", 35.0, "35 Nm", "indep-one.example", url=u1, unit="Nm"),
        _make_claim("voltage_v", 12.0, "12 V", "indep-two.example", url=u2, unit="V"),
        _make_claim("max_torque_hard_nm", 35.0, "35 Nm", "indep-two.example", url=u2, unit="Nm"),
    ]
    page_texts = {
        u1: _distinct_spec_text("nordic", "industrial"),
        u2: _distinct_spec_text("alpine", "carpentry"),
    }
    clusters = assign_clusters(claims, page_texts=page_texts)
    assert clusters[u1] != clusters[u2]


def test_copy_chain_tier_a_never_merged_with_tier_b_via_page_texts():
    u_a = "https://bosch-professional.com/gsr-12v-35-fc"
    u_b = "https://icecat.biz/p/bosch/gsr-12v-35-fc"
    claims = [
        _make_claim("voltage_v", 12.0, "12 V", "bosch-professional.com", url=u_a, tier="A", unit="V"),
        _make_claim("max_torque_hard_nm", 35.0, "35 Nm", "bosch-professional.com", url=u_a, tier="A", unit="Nm"),
        _make_claim("voltage_v", 12.0, "12 V", "icecat.biz", url=u_b, tier="B", unit="V"),
        _make_claim("max_torque_hard_nm", 35.0, "35 Nm", "icecat.biz", url=u_b, tier="B", unit="Nm"),
    ]
    shared = _shared_spec_text("199 EUR", "bosch-professional.com")
    clusters = assign_clusters(claims, page_texts={u_a: shared, u_b: shared})
    assert clusters[u_a] != clusters[u_b]

    for c in claims:
        c.independence_cluster = clusters[c.url]
    resolved = truth_discovery(claims, spec_index("tools/power_tools"), Ledger(), "tools/power_tools")
    assert resolved["voltage_v"].resolution is not None
    assert resolved["voltage_v"].resolution.independent_votes == 2


def test_copy_chain_tier_c_copying_tier_b_merges():
    u_b = "https://icecat.biz/p/bosch/gsr-12v-35-fc"
    u_c = "https://clone-retailer.example/gsr-12v-35-fc"
    claims = [
        _make_claim("voltage_v", 12.0, "12 V", "icecat.biz", url=u_b, tier="B", unit="V"),
        _make_claim("max_torque_hard_nm", 35.0, "35 Nm", "icecat.biz", url=u_b, tier="B", unit="Nm"),
        _make_claim("voltage_v", 12.0, "12 V", "clone-retailer.example", url=u_c, tier="C", unit="V"),
        _make_claim("max_torque_hard_nm", 35.0, "35 Nm", "clone-retailer.example", url=u_c, tier="C", unit="Nm"),
    ]
    page_texts = {
        u_b: _shared_spec_text("199 EUR", "icecat.biz"),
        u_c: _shared_spec_text("7299 UAH", "clone-retailer.example"),
    }
    clusters = assign_clusters(claims, page_texts=page_texts)
    assert clusters[u_b] == clusters[u_c]


def test_copy_chain_short_page_text_below_min_shingles_ignored():
    u1, u2 = "https://short-a.example/p", "https://short-b.example/p"
    claims = [
        _make_claim("voltage_v", 12.0, "12 V", "short-a.example", url=u1, unit="V"),
        _make_claim("voltage_v", 12.0, "12 V", "short-b.example", url=u2, unit="V"),
    ]
    short_text = "Voltage: 12 V\nWeight: 750 g\nCompact drill"
    clusters = assign_clusters(claims, page_texts={u1: short_text, u2: short_text})
    assert clusters[u1] != clusters[u2]


def test_copy_chain_minhash_large_batch_deterministic():
    claims: list[Claim] = []
    page_texts: dict[str, str] = {}
    clone_urls: list[str] = []

    for i in range(66):
        dom = f"store{i:02d}.example"
        url = f"https://{dom}/item"
        claims.append(_make_claim("voltage_v", 12.0, "12 V", dom, url=url, unit="V"))
        if i in (0, 1, 2):
            clone_urls.append(url)
            page_texts[url] = _shared_spec_text(f"{5000 + i} UAH", dom)
        else:
            page_texts[url] = _distinct_spec_text(f"alpha{i:02d}word", f"topic{i:02d}spec")

    c1 = assign_clusters(claims, page_texts=page_texts)
    c2 = assign_clusters(claims, page_texts=page_texts)
    assert c1 == c2
    assert c1[clone_urls[0]] == c1[clone_urls[1]] == c1[clone_urls[2]]
    assert len({c1[u] for u in c1}) == 64


def test_copy_chain_backward_compat_no_page_texts():
    u1, u2 = "https://shop-x.example/p", "https://shop-y.example/p"
    claims = [
        _make_claim("voltage_v", 12.0, "12 V", "shop-x.example", url=u1, unit="V"),
        _make_claim("max_torque_hard_nm", 35.0, "35 Nm", "shop-x.example", url=u1, unit="Nm"),
        _make_claim("voltage_v", 12.0, "12 V", "shop-y.example", url=u2, unit="V"),
        _make_claim("max_torque_hard_nm", 35.0, "35 Nm", "shop-y.example", url=u2, unit="Nm"),
    ]
    clusters = assign_clusters(claims)
    assert clusters[u1] != clusters[u2]


# ---------------------------------------------------------------------------
# 2. Cross-field invariants & truth_discovery constraints (pte/guard.py + pte/truth.py)
# ---------------------------------------------------------------------------


def test_cross_field_torque_soft_le_hard_pass_and_fail():
    fields_ok = {
        "max_torque_hard_nm": _make_rf(35.0, "a.example", unit="Nm"),
        "max_torque_soft_nm": _make_rf(20.0, "b.example", unit="Nm"),
    }
    trace_ok: list[str] = []
    assert cross_field(fields_ok, trace_ok) == []
    assert "torque_soft_le_hard" in fields_ok["max_torque_hard_nm"].resolution.constraints_checked
    assert "torque_soft_le_hard" in fields_ok["max_torque_soft_nm"].resolution.constraints_checked

    fields_bad = {
        "max_torque_hard_nm": _make_rf(20.0, "a.example", unit="Nm"),
        "max_torque_soft_nm": _make_rf(35.0, "b.example", unit="Nm"),
    }
    trace_bad: list[str] = []
    warns = cross_field(fields_bad, trace_bad)
    assert any("torque_soft_le_hard" in w for w in warns)
    for k in ("max_torque_hard_nm", "max_torque_soft_nm"):
        assert fields_bad[k].status == "conflict"
        assert fields_bad[k].value is None
        assert len(fields_bad[k].candidates) >= 2
        assert fields_bad[k].confidence <= 0.4


def test_cross_field_ram_le_storage_pass_and_fail():
    fields_ok = {
        "ram_gb": _make_rf(8.0, "a.example", unit="GB"),
        "storage_gb": _make_rf(256.0, "b.example", unit="GB"),
    }
    assert cross_field(fields_ok, []) == []
    assert "ram_le_storage" in fields_ok["ram_gb"].resolution.constraints_checked
    assert "ram_le_storage" in fields_ok["storage_gb"].resolution.constraints_checked

    fields_bad = {
        "ram_gb": _make_rf(256.0, "a.example", unit="GB"),
        "storage_gb": _make_rf(128.0, "b.example", unit="GB"),
    }
    warns = cross_field(fields_bad, [])
    assert any("ram_le_storage" in w for w in warns)
    assert fields_bad["ram_gb"].status == "conflict"
    assert fields_bad["storage_gb"].status == "conflict"
    assert len(fields_bad["ram_gb"].candidates) >= 2
    assert len(fields_bad["storage_gb"].candidates) >= 2


def test_cross_field_display_fits_body_pass_and_fail():
    # Swapped width/height still passes because top-2 dimensions are sorted
    fields_ok = {
        "display_in": _make_rf(6.1, "a.example", unit="in"),
        "length_mm": _make_rf(147.6, "a.example", unit="mm"),
        "width_mm": _make_rf(7.8, "a.example", unit="mm"),
        "height_mm": _make_rf(71.6, "a.example", unit="mm"),
    }
    assert cross_field(fields_ok, []) == []
    assert "display_fits_body" in fields_ok["display_in"].resolution.constraints_checked

    # Oversized display downgrades only display_in; body dimensions remain intact
    fields_bad = {
        "display_in": _make_rf(10.0, "bad.example", unit="in"),
        "length_mm": _make_rf(147.6, "a.example", unit="mm"),
        "width_mm": _make_rf(71.6, "a.example", unit="mm"),
        "height_mm": _make_rf(7.8, "a.example", unit="mm"),
    }
    warns = cross_field(fields_bad, [])
    assert any("display_fits_body" in w for w in warns)
    assert fields_bad["display_in"].status == "conflict"
    assert fields_bad["display_in"].value is None
    assert len(fields_bad["display_in"].candidates) >= 2
    assert fields_bad["length_mm"].status == "verified"
    assert fields_bad["width_mm"].status == "verified"
    assert fields_bad["height_mm"].status == "verified"


def test_cross_field_weight_context_order_pass_and_fail():
    fields_ok = {"weight_g": _make_rf(750.0, "a.example", unit="g")}
    claims_ok = [
        _make_claim("weight_g", 750.0, "750 g", "a.example", unit="g", context="net_without_battery"),
        _make_claim("weight_g", 950.0, "950 g", "b.example", unit="g", context="with_battery"),
        _make_claim("weight_g", 1600.0, "1600 g", "c.example", unit="g", context="package"),
    ]
    assert cross_field(fields_ok, [], claims=claims_ok) == []
    assert "weight_context_order" in fields_ok["weight_g"].resolution.constraints_checked

    fields_bad = {"weight_g": _make_rf(1200.0, "a.example", unit="g")}
    claims_bad = [
        _make_claim("weight_g", 1200.0, "1200 g", "a.example", unit="g", context="net_without_battery"),
        _make_claim("weight_g", 800.0, "800 g", "b.example", unit="g", context="with_battery"),
    ]
    warns = cross_field(fields_bad, [], claims=claims_bad)
    assert any("weight_context_order" in w for w in warns)
    # warning-only: weight_g is NOT downgraded
    assert fields_bad["weight_g"].status == "verified"
    assert fields_bad["weight_g"].value == 1200.0


def test_cross_field_battery_ah_mah_consistency_pass_and_fail():
    fields_ok = {
        "battery_capacity_ah": _make_rf(4.0, "a.example", unit="Ah"),
        "battery_mah": _make_rf(4000.0, "b.example", unit="mAh"),
    }
    assert cross_field(fields_ok, []) == []
    assert "battery_ah_mah_consistency" in fields_ok["battery_capacity_ah"].resolution.constraints_checked
    assert "battery_ah_mah_consistency" in fields_ok["battery_mah"].resolution.constraints_checked

    fields_bad = {
        "battery_capacity_ah": _make_rf(2.0, "a.example", unit="Ah"),
        "battery_mah": _make_rf(5000.0, "b.example", unit="mAh"),
    }
    warns = cross_field(fields_bad, [])
    assert any("battery_ah_mah_consistency" in w for w in warns)
    assert fields_bad["battery_capacity_ah"].status == "conflict"
    assert fields_bad["battery_mah"].status == "conflict"
    assert len(fields_bad["battery_capacity_ah"].candidates) >= 2
    assert len(fields_bad["battery_mah"].candidates) >= 2


def test_cross_field_dimensions_positive_ratio_pass_and_warn():
    fields_ok = {
        "length_mm": _make_rf(160.0, "a.example", unit="mm"),
        "width_mm": _make_rf(75.0, "a.example", unit="mm"),
        "height_mm": _make_rf(8.0, "a.example", unit="mm"),
    }
    assert cross_field(fields_ok, []) == []
    assert "dimensions_positive_ratio" in fields_ok["length_mm"].resolution.constraints_checked

    fields_bad = {
        "length_mm": _make_rf(6000.0, "a.example", unit="mm"),
        "width_mm": _make_rf(100.0, "a.example", unit="mm"),
        "height_mm": _make_rf(5.0, "a.example", unit="mm"),
    }
    warns = cross_field(fields_bad, [])
    assert any("dimensions_positive_ratio" in w for w in warns)
    # warning-only: dimensions are NOT downgraded
    assert fields_bad["length_mm"].status == "verified"
    assert fields_bad["width_mm"].status == "verified"
    assert fields_bad["height_mm"].status == "verified"


def test_truth_discovery_populates_in_range_and_grounded():
    claims = [
        _make_claim("voltage_v", 12.0, "12 V", "bosch-professional.com", tier="A", unit="V", span="Voltage: 12 V"),
        _make_claim("color", "blue", "blue", "bosch-professional.com", tier="A", span="Color: blue"),
    ]
    resolved = truth_discovery(claims, spec_index("tools/power_tools"), Ledger(), "tools/power_tools")
    assert resolved["voltage_v"].resolution is not None
    assert resolved["voltage_v"].resolution.constraints_checked == ["in_range", "grounded"]
    assert resolved["color"].resolution is not None
    assert resolved["color"].resolution.constraints_checked == ["grounded"]


def test_schema_valid_after_cross_field_downgrade():
    fields = {
        "max_torque_hard_nm": _make_rf(20.0, "shop-a.example", unit="Nm", tier="B"),
        "max_torque_soft_nm": _make_rf(45.0, "shop-b.example", unit="Nm", tier="B"),
    }
    trace: list[str] = []
    warns = cross_field(fields, trace)
    assert any("torque_soft_le_hard" in w for w in warns)

    out = Output(
        identity={
            "status": "resolved",
            "confidence": 0.9,
            "brand": _make_rf("Bosch", "bosch-professional.com", tier="A"),
            "model": _make_rf("GSR 12V-35 FC", "bosch-professional.com", tier="A"),
            "category_path": ["tools", "power_tools"],
            "canonical_name": "Bosch GSR 12V-35 FC",
        },
        core={},
        attributes=fields,
        extra={},
        media={"images": [], "documents": [], "videos": []},
        offers=[],
        relations={"variants": [], "accessories": [], "compatible_with": [], "replaces": [], "replaced_by": []},
        unresolved=[],
        warnings=warns,
        meta=RunMeta(run_id="run_test_v04", mode="standard", rounds=1, duration_ms=10),
    )
    doc = to_document(out)
    _validate_schema(doc)
    assert doc["attributes"]["max_torque_hard_nm"]["status"] == "conflict"
    assert doc["attributes"]["max_torque_hard_nm"]["value"] is None
    assert len(doc["attributes"]["max_torque_hard_nm"]["candidates"]) >= 2


# ---------------------------------------------------------------------------
# 3. Optional barcode extractor from product images
# ---------------------------------------------------------------------------


def test_barcode_image_fail_safe_when_libs_missing(monkeypatch):
    png = _png_1x1_bytes()
    for mod in ("PIL", "PIL.Image", "zxingcpp", "pyzbar", "pyzbar.pyzbar"):
        monkeypatch.setitem(sys.modules, mod, None)
    assert barcode_image.barcode_image_available() is False
    assert barcode_image.extract_gtins_from_image_bytes(png) == []


def test_barcode_image_corrupt_bytes_fail_safe():
    assert barcode_image.extract_gtins_from_image_bytes(b"") == []
    assert barcode_image.extract_gtins_from_image_bytes(b"not-a-valid-image-payload") == []


def test_barcode_image_zxingcpp_mock_valid_invalid_and_qr_filtered(monkeypatch):
    pytest.importorskip("PIL")
    png = _png_1x1_bytes()

    class _Fmt:
        def __init__(self, name: str):
            self.name = name

    class _Result:
        def __init__(self, fmt: str, text: str):
            self.format = _Fmt(fmt)
            self.text = text

    fake_zxing = types.ModuleType("zxingcpp")
    fake_zxing.read_barcodes = lambda _img: [
        _Result("EAN13", VALID_EAN13),
        _Result("EAN13", INVALID_EAN13),
        _Result("QRCode", "https://example.com/product/123"),
        _Result("UPCA", VALID_UPCA),
        _Result("GS1DataBar", VALID_GS1_AI01),
    ]
    monkeypatch.setitem(sys.modules, "zxingcpp", fake_zxing)
    assert barcode_image.barcode_image_available() is True
    got = barcode_image.extract_gtins_from_image_bytes(png)
    assert got == [VALID_EAN13, VALID_UPCA_AS_EAN13, VALID_GS1_AS_EAN13]
    assert INVALID_EAN13 not in got


def test_barcode_image_pyzbar_fallback(monkeypatch):
    pytest.importorskip("PIL")
    png = _png_1x1_bytes()

    monkeypatch.setitem(sys.modules, "zxingcpp", None)

    fake_pyzbar_pkg = types.ModuleType("pyzbar")
    fake_pyzbar_mod = types.ModuleType("pyzbar.pyzbar")

    class _Decoded:
        def __init__(self, btype: str, data: bytes):
            self.type = btype
            self.data = data

    fake_pyzbar_mod.decode = lambda _img: [
        _Decoded("QRCODE", b"https://example.com/ignore"),
        _Decoded("EAN13", VALID_EAN13.encode("ascii")),
    ]
    monkeypatch.setitem(sys.modules, "pyzbar", fake_pyzbar_pkg)
    monkeypatch.setitem(sys.modules, "pyzbar.pyzbar", fake_pyzbar_mod)

    assert barcode_image.barcode_image_available() is True
    assert barcode_image.extract_gtins_from_image_bytes(png) == [VALID_EAN13]


def test_recover_gtins_from_images_offline_respects_no_network_and_local_map(tmp_path, monkeypatch):
    async def _run():
        urls = [f"https://img.example/p{i}.png" for i in range(4)]

        # Offline without local_map -> []
        async with Fetcher(tmp_path / "cache_empty", offline=True) as f_empty:
            assert await barcode_image.recover_gtins_from_images(urls, f_empty, max_images=3) == []

        # Offline with local_map -> respects max_images=3
        local_map: dict[str, Path] = {}
        png = _png_1x1_bytes()
        for i, u in enumerate(urls):
            p = tmp_path / f"img_{i}.png"
            p.write_bytes(png)
            local_map[u] = p

        seen_calls = 0

        def _fake_extract(_data: bytes) -> list[str]:
            nonlocal seen_calls
            seen_calls += 1
            return [VALID_EAN13] if seen_calls == 2 else []

        monkeypatch.setattr(barcode_image, "extract_gtins_from_image_bytes", _fake_extract)

        async with Fetcher(tmp_path / "cache_local", offline=True, local_map=local_map) as f_local:
            recovered = await barcode_image.recover_gtins_from_images(urls, f_local, max_images=3)
            assert recovered == [(VALID_EAN13, urls[1])]
            assert seen_calls == 3

    asyncio.run(_run())


class _StaticConnector:
    id = "static_test"
    tier = "A"
    capabilities = {"search"}

    def __init__(self, page_url: str):
        self.page_url = page_url

    async def search(self, q: QueryVariant) -> list[Lead]:
        return [Lead(url=self.page_url, title="Bosch GSR 12V-35 FC", connector=self.id, tier_hint="A", query=q.text)]

    async def lookup(self, ids: Identifiers) -> list[Lead]:
        return []


def test_pipeline_deep_mode_recovers_gtin_from_image_and_logs_trace(tmp_path, monkeypatch):
    page_url = "https://bosch-professional.com/gsr-12v-35-fc"
    img_url = "https://bosch-professional.com/media/gsr-12v-35-fc.png"
    html = f"""<!doctype html>
<html>
<head>
  <script type="application/ld+json">
  {{
    "@context": "https://schema.org",
    "@type": "Product",
    "name": "Bosch GSR 12V-35 FC",
    "brand": {{"@type": "Brand", "name": "Bosch"}},
    "image": "{img_url}"
  }}
  </script>
</head>
<body>
  <h1>Bosch GSR 12V-35 FC</h1>
  <p>Voltage: 12 V</p>
  <p>Max torque hard: 35 Nm</p>
</body>
</html>"""
    html_path = tmp_path / "page.html"
    html_path.write_text(html, encoding="utf-8")

    recover_calls: list[list[str]] = []

    async def _fake_recover(urls: list[str], fetcher: Fetcher, *, max_images: int = 3, max_bytes: int = 5 * 1024 * 1024):
        recover_calls.append(list(urls))
        return [(VALID_EAN13, urls[0])]

    monkeypatch.setattr("pte.pipeline.barcode_image_available", lambda: True)
    monkeypatch.setattr("pte.pipeline.recover_gtins_from_images", _fake_recover)

    async def _run_mode(mode: str):
        reg = ConnectorRegistry([_StaticConnector(page_url)])
        policy = DomainPolicy.default().with_overrides(tier_a=["bosch-professional.com"])
        async with Fetcher(tmp_path / f"cache_{mode}", offline=True, local_map={page_url: html_path}) as fetcher:
            pipe = Pipeline(reg, fetcher, budget=Budget(max_rounds=1), policy=policy)
            return await pipe.run("Bosch GSR 12V-35 FC", mode=mode)

    out_std = asyncio.run(_run_mode("standard"))
    assert recover_calls == []
    assert out_std.identity["gtins"].value in (None, [])

    out_deep = asyncio.run(_run_mode("deep"))
    assert recover_calls == [[img_url]]
    assert out_deep.identity["gtins"].value == [VALID_EAN13]
    assert any(
        "barcode_image: recovered GTIN" in ev and VALID_EAN13 in ev and img_url in ev
        for ev in out_deep.__dict__["_trace"]
    )
