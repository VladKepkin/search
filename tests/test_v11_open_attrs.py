"""Unit and offline E2E tests for v1.1 open-attribute discovery, clustering, and resolution."""
from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import jsonschema
import pytest

from pte.connectors import ConnectorRegistry, FixtureConnector
from pte.fetch import Fetcher
from pte.open_attrs import (
    OpenObservation,
    cluster_open_attributes,
    extract_unit_from_key,
    has_polar_conflict,
    parse_open_value,
)
from pte.pipeline import Budget, Pipeline, PipelineConfig
from pte.policy import DomainPolicy
from pte.serialize import to_document

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = ROOT / "schema" / "product.schema.json"
DEMO_FIX = ROOT / "fixtures" / "demo" / "index.json"


def _load_schema() -> dict[str, Any]:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def _validate_doc(output: Any) -> dict[str, Any]:
    doc = to_document(output)
    jsonschema.Draft202012Validator(
        _load_schema(), format_checker=jsonschema.FormatChecker()
    ).validate(doc)
    return doc


def _build_fixture(tmp_path: Path, name: str, leads: list[dict[str, Any]]) -> Path:
    base = tmp_path / name
    base.mkdir(parents=True, exist_ok=True)
    index_leads = []
    for i, lead in enumerate(leads):
        fname = f"page_{i}.html"
        (base / fname).write_text(lead["html"], encoding="utf-8")
        entry = {
            "url": lead["url"],
            "file": fname,
            "title": lead.get("title", ""),
            "snippet": lead.get("snippet", ""),
            "tier": lead.get("tier", "C"),
            "match_any": lead.get("match_any", []),
        }
        if "require_all" in lead:
            entry["require_all"] = lead["require_all"]
        if "ids" in lead:
            entry["ids"] = lead["ids"]
        index_leads.append(entry)
    idx_path = base / "index.json"
    idx_path.write_text(json.dumps({"leads": index_leads}, ensure_ascii=False), encoding="utf-8")
    return idx_path


def _run_pipeline(
    tmp_path: Path,
    index_path: Path,
    query: str,
    *,
    config: PipelineConfig | None = None,
    budget: Budget | None = None,
    cache_name: str = "cache",
) -> Any:
    fx = FixtureConnector(index_path)
    policy = DomainPolicy.default().with_overrides(tiers=fx.domain_tiers())
    fetcher = Fetcher(tmp_path / cache_name, offline=True, local_map=fx.local_map())

    async def _go() -> Any:
        async with fetcher:
            p = Pipeline(
                ConnectorRegistry([fx]),
                fetcher,
                budget=budget or Budget(max_rounds=3, max_pages=20, max_seconds=30.0),
                policy=policy,
                config=config or PipelineConfig(),
            )
            return await p.run(query)

    return asyncio.run(_go())


def _html_spec_page(
    title: str,
    rows: list[tuple[str, str]],
    *,
    lang: str = "en",
    heading: str | None = None,
    brand: str | None = None,
    mpn: str | None = None,
) -> str:
    trs = "".join(f"<tr><th>{k}</th><td>{v}</td></tr>" for k, v in rows)
    h1 = heading or title
    ld: dict[str, Any] = {"@context": "https://schema.org", "@type": "Product", "name": h1}
    if brand:
        ld["brand"] = {"@type": "Brand", "name": brand}
    if mpn:
        ld["mpn"] = mpn
    ld_json = json.dumps(ld, ensure_ascii=False)
    return (
        f'<!doctype html><html lang="{lang}"><head><meta charset="utf-8">'
        f"<title>{title}</title>"
        f'<script type="application/ld+json">{ld_json}</script></head>'
        f"<body><h1>{h1}</h1><table>{trs}</table></body></html>"
    )


def _obs(
    raw_key: str,
    raw_value: str,
    *,
    url: str,
    domain: str,
    tier: str = "B",
    lang: str = "en",
) -> OpenObservation:
    hint = extract_unit_from_key(raw_key)
    parsed = parse_open_value(raw_value, key_unit_hint=hint)
    assert parsed is not None
    val, unit, dim, kind = parsed
    return OpenObservation(
        raw_key=raw_key,
        norm_key=raw_key.lower().replace(" ", "_"),
        canon_key=raw_key.lower().replace(" ", "_"),
        raw_value=raw_value,
        value=val,
        unit=unit,
        dimension=dim,
        kind=kind,
        url=url,
        domain=domain,
        tier=tier,
        span=f"{raw_key}: {raw_value}",
        lang=lang,
    )


# ---------------------------------------------------------------------------
# 1. Unit tests for pte/open_attrs.py
# ---------------------------------------------------------------------------


def test_parse_open_value_and_key_unit_hint():
    assert parse_open_value("512-bit") == (512.0, "bit", "memory", "number")
    assert parse_open_value("288-pin") == ("288 pin", None, "dimensionless", "string")
    assert parse_open_value("14 000 r/min") == (14000.0, "rpm", "rotational_speed", "number")
    assert parse_open_value("15 bar") == (15.0, "bar", "pressure", "number")
    assert parse_open_value("1800 ml") == (1.8, "L", "volume", "number")

    hint = extract_unit_from_key("Noise level (dB)")
    assert hint == "dB"
    assert parse_open_value("72", key_unit_hint=hint) == (72.0, "dB", "sound", "number")


def test_cross_lingual_clustering_en_uk_de_pressure():
    raw = [
        _obs("Pump pressure", "15 bar", url="https://a.example/p", domain="a.example", tier="A", lang="en"),
        _obs("Тиск помпи", "15 бар", url="https://b.example/p", domain="b.example", tier="B", lang="uk"),
        _obs("Pumpendruck", "15 bar", url="https://c.example/p", domain="c.example", tier="C", lang="de"),
    ]
    clusters = cluster_open_attributes(raw)
    assert len(clusters) == 1
    cl = clusters[0]
    assert cl.canonical_key == "pressure"
    assert cl.dimension == "pressure"
    assert cl.unit == "bar"
    assert set(cl.domains) == {"a.example", "b.example", "c.example"}


def test_cross_lingual_clustering_en_uk_de_limiting_speed():
    raw = [
        _obs("Limiting speed", "14 000 r/min", url="https://skf.example/6205", domain="skf.example", tier="A", lang="en"),
        _obs(
            "Гранична частота обертання",
            "14000 об/хв",
            url="https://shop.ua/6205",
            domain="shop.ua",
            tier="C",
            lang="uk",
        ),
        _obs("Grenzdrehzahl", "14000 r/min", url="https://shop.de/6205", domain="shop.de", tier="B", lang="de"),
    ]
    clusters = cluster_open_attributes(raw)
    assert len(clusters) == 1
    cl = clusters[0]
    assert cl.canonical_key == "limiting_speed"
    assert cl.dimension == "rotational_speed"
    assert cl.unit == "rpm"
    assert len(cl.domains) == 3


def test_same_url_cannot_link_guard():
    url = "https://skf.example/6205-2rs"
    raw = [
        _obs("Bore diameter", "25 mm", url=url, domain="skf.example", tier="A"),
        _obs("Outside diameter", "52 mm", url=url, domain="skf.example", tier="A"),
    ]
    clusters = cluster_open_attributes(raw)
    assert len(clusters) == 2
    by_key = {c.canonical_key: c for c in clusters}
    assert "bore_diameter" in by_key
    assert "outer_diameter" in by_key
    assert by_key["bore_diameter"].observations[0].value == 25.0
    assert by_key["outer_diameter"].observations[0].value == 52.0


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("bore_diameter", "outer_diameter"),
        ("dynamic_load", "static_load"),
        ("base_clock", "boost_clock"),
        ("min_temp", "max_temp"),
        ("axis_x", "axis_y"),
    ],
)
def test_has_polar_conflict(a: str, b: str):
    assert has_polar_conflict(a, b) is True


def test_homonym_dimension_split_capacity():
    raw = [
        _obs("Capacity", "1.8 l", url="https://a.example/coffee", domain="a.example", tier="A"),
        _obs("Capacity", "250 g", url="https://a.example/coffee", domain="a.example", tier="A"),
    ]
    clusters = cluster_open_attributes(raw)
    assert len(clusters) == 2
    keys = {c.canonical_key for c in clusters}
    dims = {c.dimension for c in clusters}
    assert dims == {"volume", "mass"}
    assert "capacity" not in keys
    assert any(k.endswith("_l") for k in keys)
    assert any(k.endswith("_g") for k in keys)


# ---------------------------------------------------------------------------
# 2. Full offline E2E Pipeline tests on generic products (zero YAML)
# ---------------------------------------------------------------------------


def test_e2e_skf_6205_2rs_bearing(tmp_path: Path):
    leads = [
        {
            "url": "https://skf.com/products/6205-2rs",
            "title": "SKF 6205-2RS Deep groove ball bearing",
            "snippet": "SKF 6205-2RS official technical specifications",
            "tier": "A",
            "match_any": ["6205", "SKF"],
            "html": _html_spec_page(
                "SKF 6205-2RS Deep groove ball bearing",
                [
                    ("Bore diameter", "25 mm"),
                    ("Outside diameter", "52 mm"),
                    ("Width", "15 mm"),
                    ("Basic dynamic load rating", "14.8 kN"),
                    ("Basic static load rating", "7.8 kN"),
                    ("Limiting speed", "14 000 r/min"),
                ],
                lang="en",
            ),
        },
        {
            "url": "https://kugellager-express.de/skf-6205-2rs",
            "title": "SKF 6205-2RS Rillenkugellager",
            "snippet": "Technische Daten SKF 6205-2RS",
            "tier": "B",
            "match_any": ["6205", "SKF"],
            "html": _html_spec_page(
                "SKF 6205-2RS Rillenkugellager",
                [
                    ("Innendurchmesser", "25 mm"),
                    ("Außendurchmesser", "52 mm"),
                    ("Dynamische Tragzahl", "14,8 kN"),
                    ("Statische Tragzahl", "7,8 kN"),
                    ("Grenzdrehzahl", "14000 r/min"),
                ],
                lang="de",
            ),
        },
        {
            "url": "https://bearing-shop.ua/skf-6205-2rs",
            "title": "Підшипник SKF 6205-2RS",
            "snippet": "Характеристики підшипника SKF 6205-2RS",
            "tier": "C",
            "match_any": ["6205", "SKF"],
            "html": _html_spec_page(
                "Підшипник SKF 6205-2RS",
                [
                    ("Внутрішній діаметр", "25 mm"),
                    ("Зовнішній діаметр", "52 mm"),
                    ("Динамічне навантаження", "14,8 kN"),
                    ("Статичне навантаження", "7,8 kN"),
                    ("Гранична частота обертання", "14000 об/хв"),
                ],
                lang="uk",
            ),
        },
    ]
    idx = _build_fixture(tmp_path, "skf_6205", leads)
    out = _run_pipeline(tmp_path, idx, "SKF 6205-2RS", cache_name="cache_skf")

    assert out.identity["category_path"] == ["generic"]
    attrs = out.attributes

    for key, expected in [
        ("bore_diameter", 25.0),
        ("outer_diameter", 52.0),
        ("dynamic_load", 14.8),
        ("static_load", 7.8),
        ("limiting_speed", 14000.0),
    ]:
        assert key in attrs, f"Missing {key} in {sorted(attrs)}"
        assert attrs[key].status == "verified", f"{key} status={attrs[key].status}"
        assert attrs[key].value == pytest.approx(expected, rel=1e-3)

    # Bore (25 mm) and Outer (52 mm) stayed distinct; Dynamic (14.8 kN) and Static (7.8 kN) stayed distinct.
    assert attrs["bore_diameter"].value != attrs["outer_diameter"].value
    assert attrs["dynamic_load"].value != attrs["static_load"].value

    _validate_doc(out)


def test_e2e_nvidia_rtx_5090_gpu_and_r3_hole_round(tmp_path: Path):
    leads = [
        {
            "url": "https://nvidia.com/geforce/rtx-5090",
            "title": "NVIDIA GeForce RTX 5090 GDDR7",
            "snippet": "NVIDIA RTX 5090 GDDR7 specifications",
            "tier": "A",
            "match_any": ["RTX 5090", "RTX5090"],
            "html": _html_spec_page(
                "NVIDIA GeForce RTX 5090 GDDR7",
                [
                    ("Memory Interface Width", "512-bit"),
                    ("Boost Clock", "2.41 GHz"),
                    ("Base Clock", "2.01 GHz"),
                ],
                lang="en",
            ),
        },
        {
            "url": "https://techpowerup.example/gpu-specs/rtx-5090",
            "title": "NVIDIA GeForce RTX 5090 GDDR7 Specs",
            "snippet": "RTX 5090 GDDR7 GPU specs database",
            "tier": "B",
            "match_any": ["RTX 5090", "RTX5090"],
            "html": _html_spec_page(
                "NVIDIA GeForce RTX 5090 GDDR7 Specs",
                [
                    ("Memory Bus", "512 bit"),
                    ("Boost Clock", "2407 MHz"),
                    ("Base Clock", "2017 MHz"),
                    ("Memory Bandwidth", "1792 GB/s"),
                ],
                lang="en",
            ),
        },
        {
            "url": "https://gpu-shop.ua/nvidia-rtx-5090",
            "title": "Відеокарта NVIDIA RTX 5090 GDDR7",
            "snippet": "Характеристики RTX 5090 GDDR7",
            "tier": "C",
            "match_any": ["RTX 5090", "RTX5090"],
            "html": _html_spec_page(
                "Відеокарта NVIDIA RTX 5090 GDDR7",
                [
                    ("Розрядність шини пам'яті", "512 біт"),
                    ("Частота Boost", "2407 MHz"),
                    ("Базова частота", "2017 MHz"),
                ],
                lang="uk",
            ),
        },
        {
            "url": "https://bench-db.example/rtx-5090-bandwidth",
            "title": "NVIDIA RTX 5090 GDDR7 Memory Bandwidth",
            "snippet": "RTX 5090 GDDR7 memory bandwidth benchmark specs",
            "tier": "B",
            "require_all": ["RTX 5090", "bandwidth"],
            "html": _html_spec_page(
                "NVIDIA RTX 5090 GDDR7 Memory Bandwidth",
                [
                    ("Memory Bandwidth", "1792 GB/s"),
                ],
                lang="en",
            ),
        },
    ]
    idx = _build_fixture(tmp_path, "rtx_5090", leads)
    out = _run_pipeline(tmp_path, idx, "NVIDIA RTX 5090 GDDR7", cache_name="cache_rtx")

    # GDDR7 must NOT trigger electronics/memory ontology.
    assert out.identity["category_path"] == ["generic"]

    attrs = out.attributes
    assert "memory_bus" in attrs
    assert attrs["memory_bus"].status == "verified"
    assert attrs["memory_bus"].value == 512.0
    assert attrs["memory_bus"].unit == "bit"
    # Rescued from width_mm.
    assert "width_mm" not in out.core or out.core["width_mm"].value != 512.0

    # Boost Clock (2.41 GHz & 2407 MHz) merged separately from Base Clock (2.01 GHz).
    assert "boost_clock" in attrs
    assert attrs["boost_clock"].status == "verified"
    assert attrs["boost_clock"].value == pytest.approx(2.41e9, rel=0.01)
    assert "base_clock" in attrs
    assert attrs["base_clock"].status == "verified"
    assert attrs["base_clock"].value == pytest.approx(2.01e9, rel=0.01)
    assert attrs["boost_clock"].value != attrs["base_clock"].value

    # R3 hole-driven round chased memory_bandwidth (single_source) instead of color/in_the_box.
    assert out.meta.rounds >= 2
    trace_queries = out.__dict__.get("_run_trace", {}).get("queries", [])
    target_fields = {q.get("target_field") for q in trace_queries}
    assert "memory_bandwidth" in target_fields
    assert "color" not in target_fields
    assert "in_the_box" not in target_fields
    assert "memory_bandwidth" in attrs
    assert attrs["memory_bandwidth"].status == "verified"
    assert attrs["memory_bandwidth"].value == 1792.0

    _validate_doc(out)


def test_e2e_delonghi_magnifica_s(tmp_path: Path):
    leads = [
        {
            "url": "https://delonghi.com/magnifica-s",
            "title": "DeLonghi Magnifica S ECAM",
            "snippet": "DeLonghi Magnifica S official specs",
            "tier": "A",
            "match_any": ["Magnifica", "DeLonghi"],
            "html": _html_spec_page(
                "DeLonghi Magnifica S ECAM",
                [
                    ("Pump pressure", "15 bar"),
                    ("Water tank capacity", "1.8 l"),
                    ("Bean container capacity", "250 g"),
                ],
                lang="en",
            ),
        },
        {
            "url": "https://coffee-shop.ua/delonghi-magnifica-s",
            "title": "Кавомашина DeLonghi Magnifica S",
            "snippet": "Характеристики кавомашини DeLonghi Magnifica S",
            "tier": "B",
            "match_any": ["Magnifica", "DeLonghi"],
            "html": _html_spec_page(
                "Кавомашина DeLonghi Magnifica S",
                [
                    ("Тиск помпи", "15 бар"),
                    ("Об'єм резервуара для води", "1,8 л"),
                    ("Ємність контейнера для зерен", "250 г"),
                ],
                lang="uk",
            ),
        },
        {
            "url": "https://kaffee-markt.de/delonghi-magnifica-s",
            "title": "DeLonghi Magnifica S Kaffeevollautomat",
            "snippet": "Datenblatt DeLonghi Magnifica S",
            "tier": "C",
            "match_any": ["Magnifica", "DeLonghi"],
            "html": _html_spec_page(
                "DeLonghi Magnifica S Kaffeevollautomat",
                [
                    ("Pumpendruck", "15 bar"),
                    ("Fassungsvermögen Wassertank", "1800 ml"),
                    ("Bohnenbehälter", "250 g"),
                ],
                lang="de",
            ),
        },
    ]
    idx = _build_fixture(tmp_path, "delonghi", leads)
    out = _run_pipeline(tmp_path, idx, "DeLonghi Magnifica S", cache_name="cache_coffee")

    assert out.identity["category_path"] == ["generic"]
    attrs = out.attributes

    assert attrs["pressure"].status == "verified"
    assert attrs["pressure"].value == 15.0
    assert attrs["pressure"].unit == "bar"

    assert attrs["water_tank_capacity"].status == "verified"
    assert attrs["water_tank_capacity"].value == pytest.approx(1.8, rel=1e-3)
    assert attrs["water_tank_capacity"].unit == "L"

    assert attrs["bean_container_capacity"].status == "verified"
    assert attrs["bean_container_capacity"].value == 250.0
    assert attrs["bean_container_capacity"].unit == "g"

    _validate_doc(out)


# ---------------------------------------------------------------------------
# 3. open_attributes_mode routing tests
# ---------------------------------------------------------------------------


def _ensure_demo_fixture() -> None:
    if not DEMO_FIX.exists():
        subprocess.run([sys.executable, str(ROOT / "fixtures/demo/build.py")], check=True)


def test_open_attributes_mode_generic_auto_vs_extra(tmp_path: Path):
    leads = [
        {
            "url": "https://brand.example/widget-x1",
            "title": "Widget X1",
            "snippet": "Widget X1 specs",
            "tier": "A",
            "match_any": ["Widget X1"],
            "html": _html_spec_page("Widget X1", [("Pump pressure", "15 bar")]),
        },
        {
            "url": "https://shop.example/widget-x1",
            "title": "Widget X1 Store",
            "snippet": "Widget X1 specs",
            "tier": "B",
            "match_any": ["Widget X1"],
            "html": _html_spec_page("Widget X1 Store", [("Pump pressure", "15 bar")]),
        },
    ]
    idx = _build_fixture(tmp_path, "widget_modes", leads)

    out_auto = _run_pipeline(
        tmp_path,
        idx,
        "Widget X1",
        config=PipelineConfig(open_attributes=True, open_attributes_mode="auto"),
        cache_name="cache_auto",
    )
    assert out_auto.identity["category_path"] == ["generic"]
    assert "pressure" in out_auto.attributes
    assert "pressure" not in out_auto.extra

    out_extra = _run_pipeline(
        tmp_path,
        idx,
        "Widget X1",
        config=PipelineConfig(open_attributes=True, open_attributes_mode="extra"),
        cache_name="cache_extra",
    )
    assert out_extra.identity["category_path"] == ["generic"]
    assert "pressure" not in out_extra.attributes
    assert "pressure" in out_extra.extra


def test_open_attributes_mode_demo_power_tools_auto_vs_attributes(tmp_path: Path):
    _ensure_demo_fixture()

    # Copy demo fixture into tmp_path and inject an open key ("Grip diameter") not in tools/power_tools YAML.
    fx_dir = tmp_path / "demo_copy"
    fx_dir.mkdir()
    index = json.loads(DEMO_FIX.read_text(encoding="utf-8"))
    for lead in index["leads"]:
        src = DEMO_FIX.parent / lead["file"]
        dst = fx_dir / lead["file"]
        if src.suffix == ".html" and lead["file"] in ("manufacturer.html", "shop-a.html"):
            html = src.read_text(encoding="utf-8").replace(
                "</table>",
                "<tr><th>Grip diameter</th><td>45 mm</td></tr></table>",
            )
            dst.write_text(html, encoding="utf-8")
        else:
            dst.write_bytes(src.read_bytes())
    demo_idx = fx_dir / "index.json"
    demo_idx.write_text(json.dumps(index, ensure_ascii=False), encoding="utf-8")

    out_auto = _run_pipeline(
        tmp_path,
        demo_idx,
        "Bosch GSR 12V-35 FC",
        config=PipelineConfig(open_attributes=True, open_attributes_mode="auto"),
        cache_name="cache_bosch_auto",
    )
    assert out_auto.identity["category_path"] == ["tools", "power_tools"]
    assert "grip_diameter" in out_auto.extra
    assert "grip_diameter" not in out_auto.attributes

    out_attrs = _run_pipeline(
        tmp_path,
        demo_idx,
        "Bosch GSR 12V-35 FC",
        config=PipelineConfig(open_attributes=True, open_attributes_mode="attributes"),
        cache_name="cache_bosch_attrs",
    )
    assert out_attrs.identity["category_path"] == ["tools", "power_tools"]
    assert "grip_diameter" in out_attrs.attributes
    assert "grip_diameter" not in out_attrs.extra
