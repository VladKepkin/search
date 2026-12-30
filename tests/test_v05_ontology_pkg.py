"""Tests for v0.5: external YAML ontology, extra auto-growth, schema-on-demand, PKG storage, and refresh mode."""
from __future__ import annotations

import asyncio
import copy
import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import jsonschema
import pytest

from pte.connectors import ConnectorRegistry, FixtureConnector
from pte.fetch import Fetcher
from pte.models import Lead, Page, QueryVariant, SourceRef, now_iso
from pte.ontology import (
    ATTRS,
    CATEGORIES,
    IDENTITY_STOP_KEYS,
    ONTOLOGY_VERSION,
    UI_AND_BOILERPLATE_STOP_KEYS,
    AttrSpec,
    AttributeDef,
    OntologyValidationError,
    attribute_by_alias,
    detect_category,
    infer_extra_spec,
    is_valid_extra_candidate,
    load_ontology,
    normalize_extra_key,
    parse_custom_schema,
    schema_for_category,
    suggest_ontology_additions,
)
from pte.pipeline import Pipeline
from pte.policy import DomainPolicy
from pte.serialize import to_document
from pte.storage.base import ProductRecord, RunRecord, make_canonical_alias
from pte.storage.postgres import PostgresStorage
from pte.storage.sqlite import SQLiteStorage
from pte.truth import Ledger

ROOT = Path(__file__).resolve().parents[1]
ONTOLOGIES_DIR = ROOT / "ontologies"
FIX = ROOT / "fixtures" / "demo" / "index.json"
SCHEMA_PATH = ROOT / "schema" / "product.schema.json"


def _validate_doc(out) -> dict[str, Any]:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    doc = to_document(out)
    jsonschema.Draft202012Validator(schema, format_checker=jsonschema.FormatChecker()).validate(doc)
    return doc


def _ensure_demo_fixtures() -> None:
    if not FIX.exists():
        subprocess.run([sys.executable, str(ROOT / "fixtures/demo/build.py")], check=True)


class _StubConnector:
    capabilities = frozenset({"search"})

    def __init__(self, id: str, urls: list[str], tier_hint: str = "A") -> None:
        self.id = id
        self._urls = urls
        self._tier_hint = tier_hint

    async def search(self, queries: list[QueryVariant]) -> list[Lead]:
        return [Lead(url=u, title=u, snippet="", connector=self.id, tier_hint=self._tier_hint) for u in self._urls]

    async def lookup(self, ids) -> list[Lead]:
        return []


def _make_html_page(url: str, domain: str, title: str, rows: list[tuple[str, str]]) -> Page:
    trs = "\n".join(f"<tr><th>{k}</th><td>{v}</td></tr>" for k, v in rows)
    ld = json.dumps({"@context": "https://schema.org", "@type": "Product", "name": title})
    html = (
        f'<html><head><title>{title}</title>'
        f'<script type="application/ld+json">{ld}</script>'
        f'</head><body><h1>{title}</h1><table>{trs}</table></body></html>'
    )
    text = f"{title}\n" + "\n".join(f"{k}: {v}" for k, v in rows)
    return Page(
        url=url,
        final_url=url,
        domain=domain,
        status=200,
        mime="text/html",
        html=html,
        text=text,
        snapshot=f"sha256:{'a' * 64}",
        fetched_at=now_iso(),
    )


class _FakeFetcher:
    def __init__(self, pages: dict[str, Page]) -> None:
        self._pages = pages
        self.offline = True
        self.bypass_calls: list[bool] = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def fetch_many(self, urls: list[str], *, bypass_cache: bool = False, on_rejected=None) -> list[Page]:
        self.bypass_calls.append(bypass_cache)
        out: list[Page] = []
        seen: set[str] = set()
        for u in urls:
            if u in seen:
                continue
            seen.add(u)
            if u in self._pages:
                out.append(self._pages[u])
        return out


# ---------------------------------------------------------------------------
# 1. External YAML ontology & inheritance
# ---------------------------------------------------------------------------


class TestExternalOntology:
    def test_loads_ten_plus_categories_and_version(self):
        reg = load_ontology(ONTOLOGIES_DIR)
        assert ONTOLOGY_VERSION == "2026.12"
        assert reg.version == "2026.12"
        cats = reg.list_categories()
        assert len(cats) >= 10
        assert "generic" in cats
        assert "tools/power_tools" in cats
        assert "electronics" in cats
        assert "electronics/smartphones" in cats
        assert "electronics/laptops" in cats

    def test_extends_inheritance_electronics_children(self):
        reg = load_ontology(ONTOLOGIES_DIR)
        parent = reg.get_category("electronics")
        phones = reg.get_category("electronics/smartphones")
        laptops = reg.get_category("electronics/laptops")
        assert parent is not None and phones is not None and laptops is not None
        assert phones.extends == "electronics"
        assert laptops.extends == "electronics"
        parent_keys = {a.key for a in parent.own_attrs}
        assert parent_keys
        assert parent_keys.issubset({a.key for a in phones.attrs})
        assert parent_keys.issubset({a.key for a in laptops.attrs})
        assert "storage_gb" in {a.key for a in phones.own_attrs}
        assert "cpu" in {a.key for a in laptops.own_attrs}

    def test_child_category_overrides_parent_attribute(self, tmp_path: Path):
        (tmp_path / "core.yaml").write_text(
            'ontology_version: "2026.12"\nid: "core"\nextends: null\ncore_attributes: []\n',
            encoding="utf-8",
        )
        (tmp_path / "parent.yaml").write_text(
            """
id: "parent"
extends: "core"
attributes:
  - key: "voltage_v"
    kind: "number"
    unit: "V"
    range: [1, 100]
    weight: 0.4
""",
            encoding="utf-8",
        )
        (tmp_path / "child.yaml").write_text(
            """
id: "parent/child"
extends: "parent"
attributes:
  - key: "voltage_v"
    kind: "number"
    unit: "V"
    range: [5, 48]
    weight: 0.95
""",
            encoding="utf-8",
        )
        reg = load_ontology(tmp_path)
        child = reg.get_category("parent/child")
        assert child is not None
        v_specs = [a for a in child.attrs if a.key == "voltage_v"]
        assert len(v_specs) == 1
        assert v_specs[0].range == (5.0, 48.0)
        assert v_specs[0].weight == 0.95

    def test_cycle_detection_raises(self, tmp_path: Path):
        (tmp_path / "core.yaml").write_text(
            'ontology_version: "2026.12"\nid: "core"\nextends: null\ncore_attributes: []\n',
            encoding="utf-8",
        )
        (tmp_path / "a.yaml").write_text('id: "a"\nextends: "b"\nattributes: []\n', encoding="utf-8")
        (tmp_path / "b.yaml").write_text('id: "b"\nextends: "a"\nattributes: []\n', encoding="utf-8")
        with pytest.raises(OntologyValidationError, match="[Cc]ycle"):
            load_ontology(tmp_path)

    def test_unknown_parent_raises(self, tmp_path: Path):
        (tmp_path / "core.yaml").write_text(
            'ontology_version: "2026.12"\nid: "core"\nextends: null\ncore_attributes: []\n',
            encoding="utf-8",
        )
        (tmp_path / "orphan.yaml").write_text('id: "orphan"\nextends: "ghost"\nattributes: []\n', encoding="utf-8")
        with pytest.raises(OntologyValidationError, match="unknown parent"):
            load_ontology(tmp_path)

    @pytest.mark.parametrize(
        ("query", "expected_cat"),
        [
            ("Bosch GSR 12V-35 FC", "tools/power_tools"),
            ("Lenovo ThinkPad X1 Carbon Gen 12", "electronics/laptops"),
            ("Bambu Lab X1C", "manufacturing/3d_printers"),
            ("Creality Ender 3 V3", "manufacturing/3d_printers"),
            ("MikroTik hAP ax3", "electronics/networking"),
            ("Sony WH-1000XM5", "electronics/audio"),
            ("Siemens 6ES7214-1AG40-0XB0", "industrial/components"),
        ],
    )
    def test_detect_category_known_products(self, query: str, expected_cat: str):
        cat, score = detect_category(query)
        assert cat == expected_cat
        assert score > 0.5

    def test_backward_compatibility_helpers(self):
        assert AttributeDef is AttrSpec
        spec = attribute_by_alias("drehmoment hart", category="tools/power_tools")
        assert spec is not None and spec.key == "max_torque_hard_nm"
        schema = schema_for_category("tools/power_tools")
        assert schema["category"] == "tools/power_tools"
        assert schema["ontology_version"] == "2026.12"
        assert "max_torque_hard_nm" in schema["properties"]
        assert "weight_g" in schema["properties"]


# ---------------------------------------------------------------------------
# 2. Extra collection & Ontology Auto-Growth
# ---------------------------------------------------------------------------


class TestExtraAndAutoGrowth:
    def test_stop_keys_and_forum_kv_filtered(self):
        for k in list(IDENTITY_STOP_KEYS)[:5]:
            assert not is_valid_extra_candidate(k, "Bosch", f"{k}: Bosch", extractor="kv", page_kind="product", tier="A")
        for k in list(UI_AND_BOILERPLATE_STOP_KEYS)[:5]:
            assert not is_valid_extra_candidate(k, "Yes", f"{k}: Yes", extractor="kv", page_kind="product", tier="A")
        # Noisy forum kv must be rejected
        assert not is_valid_extra_candidate(
            "vibration_level", "2.5 m/s2", "vibration_level: 2.5 m/s2", extractor="kv", page_kind="forum", tier="D"
        )
        # Valid product spec on tier A/B product page is accepted
        assert is_valid_extra_candidate(
            "Noise level (dB)", "72 dB", "Noise level (dB): 72 dB", extractor="kv", page_kind="product", tier="A"
        )
        assert normalize_extra_key("Noise level (dB)") == "noise_level"
        assert normalize_extra_key("http://example.com/foo") is None
        assert normalize_extra_key("What is this?") is None

    def test_pipeline_collects_extra_without_mutating_core_or_attributes(self, tmp_path: Path):
        store = SQLiteStorage(tmp_path / "extra.db")
        try:
            u1 = "https://maker.example/gsr-12v-99"
            u2 = "https://shop.example/gsr-12v-99"
            pages = {
                u1: _make_html_page(
                    u1,
                    "maker.example",
                    "Bosch GSR 12V-99 Cordless Drill",
                    [
                        ("Voltage", "12 V"),
                        ("Belt Hook Material", "Stainless Steel"),
                        ("Spindle Lock", "yes"),
                        ("Author", "admin"),
                    ],
                ),
                u2: _make_html_page(
                    u2,
                    "shop.example",
                    "Bosch GSR 12V-99",
                    [
                        ("Voltage", "12 V"),
                        ("Belt Hook Material", "Stainless Steel"),
                        ("Spindle Lock", "yes"),
                    ],
                ),
            }
            policy = DomainPolicy.default().with_overrides(tiers={"maker.example": "A", "shop.example": "B"})
            pipe = Pipeline(
                ConnectorRegistry([_StubConnector("stub", [u1, u2])]),
                _FakeFetcher(pages),
                policy=policy,
                storage=store,
            )
            out = asyncio.run(pipe.run("Bosch GSR 12V-99"))
            doc = _validate_doc(out)
            assert "voltage_v" in out.attributes
            assert out.attributes["voltage_v"].value == 12
            assert "belt_hook_material" in out.extra
            assert "spindle_lock" in out.extra
            assert "author" not in out.extra
            assert "belt_hook_material" not in out.core
            assert "belt_hook_material" not in out.attributes
            for rf in out.extra.values():
                assert rf.status != "unknown"
            assert set(doc["extra"].keys()) == set(out.extra.keys())
            # Recorded in SQLite extra_key_stats
            stats = store.get_extra_key_stats(category="tools/power_tools")
            assert {s.normalized_key for s in stats} >= {"belt_hook_material", "spindle_lock"}
        finally:
            store.close()

    def test_demo_fixture_extra_is_valid_if_present(self, tmp_path: Path):
        _ensure_demo_fixtures()
        store = SQLiteStorage(tmp_path / "demo_extra.db")
        try:
            fx = FixtureConnector(FIX)
            policy = DomainPolicy.default().with_overrides(tiers=fx.domain_tiers())
            fetcher = Fetcher(tmp_path / "cache", offline=True, local_map=fx.local_map())

            async def go():
                async with fetcher:
                    return await Pipeline(
                        ConnectorRegistry([fx]), fetcher, policy=policy, storage=store
                    ).run("Bosch GSR 12V-35 FC")

            out = asyncio.run(go())
            _validate_doc(out)
            for rf in out.extra.values():
                assert rf.status != "unknown"
        finally:
            store.close()

    def test_record_extra_keys_and_suggest_ontology_additions(self, tmp_path: Path):
        store = SQLiteStorage(tmp_path / "suggest.db")
        try:
            now = now_iso()
            store.record_extra_keys([
                ("tools/power_tools", "Noise Level", "noise_level", "72 dB", now),
                ("tools/power_tools", "Noise Level", "noise_level", "74 dB", now),
                ("tools/power_tools", "Noise Level", "noise_level", "73 dB", now),
                ("tools/power_tools", "Spindle Lock", "spindle_lock", "yes", now),
            ])
            stats = store.get_extra_key_stats(category="tools/power_tools", min_seen=3)
            assert len(stats) == 1
            assert stats[0].normalized_key == "noise_level"
            assert stats[0].seen_count == 3
            assert len(stats[0].sample_values) == 3

            class _ObsAdapter:
                def iter_extra_observations(self, category=None):
                    for s in store.get_extra_key_stats(category=category, min_seen=1):
                        yield {
                            "category": s.category,
                            "key": s.normalized_key,
                            "values": list(s.sample_values),
                            "domains": ["maker.example", "shop.example"],
                            "count": s.seen_count,
                        }

            suggestions = suggest_ontology_additions(_ObsAdapter(), category="tools/power_tools", min_seen=3)
            assert len(suggestions) == 1
            sug = suggestions[0]
            assert sug.key == "noise_level"
            assert sug.seen_count == 3
            assert sug.inferred_kind == "number"
            assert sug.inferred_unit == "dB"
            assert sug.suggested_spec["key"] == "noise_level"
            assert "noise level" in sug.suggested_spec["synonyms"]
        finally:
            store.close()


# ---------------------------------------------------------------------------
# 3. Schema-on-Demand
# ---------------------------------------------------------------------------


class TestSchemaOnDemand:
    def test_parse_custom_schema_dsl_list_and_json_schema(self):
        dsl = parse_custom_schema("ip_rating,noise_level_db:number:dB,reversible:bool")
        assert [s.key for s in dsl] == ["ip_rating", "noise_level_db", "reversible"]
        assert dsl[0].kind == "string"
        assert dsl[1].kind == "number" and dsl[1].unit == "dB"
        assert dsl[2].kind == "bool"

        lst = parse_custom_schema(["vibration:number:m/s2", {"key": "led_light", "kind": "bool"}])
        assert [s.key for s in lst] == ["vibration", "led_light"]
        assert lst[0].unit == "m/s2"
        assert lst[1].kind == "bool"

        js = parse_custom_schema({
            "type": "object",
            "properties": {
                "sound_pressure_db": {"type": "number", "unit": "dB", "minimum": 20, "maximum": 140},
                "has_brake": {"type": "boolean", "title": "Electronic Brake"},
            },
        })
        assert {s.key for s in js} == {"sound_pressure_db", "has_brake"}
        sp = next(s for s in js if s.key == "sound_pressure_db")
        assert sp.kind == "number" and sp.unit == "dB" and sp.range == (20.0, 140.0)
        hb = next(s for s in js if s.key == "has_brake")
        assert hb.kind == "bool" and "Electronic Brake" in hb.synonyms

    def test_pipeline_extracts_custom_field_without_global_mutation(self):
        cats_before = copy.deepcopy(CATEGORIES)
        attrs_before = dict(ATTRS)

        u1 = "https://maker.example/drill-x1"
        pages = {
            u1: _make_html_page(
                u1,
                "maker.example",
                "Bosch GSR 12V-88 Drill",
                [
                    ("Voltage", "12 V"),
                    ("custom noise db", "71 dB"),
                    ("custom reversible flag", "yes"),
                ],
            )
        }
        policy = DomainPolicy.default().with_overrides(tiers={"maker.example": "A"})
        pipe = Pipeline(
            ConnectorRegistry([_StubConnector("stub", [u1])]),
            _FakeFetcher(pages),
            policy=policy,
        )
        out = asyncio.run(pipe.run("Bosch GSR 12V-88", schema="custom_noise_db:number:dB,custom_reversible_flag:bool"))
        _validate_doc(out)
        assert out.attributes["custom_noise_db"].value == 71
        assert out.attributes["custom_noise_db"].unit == "dB"
        assert out.attributes["custom_reversible_flag"].value is True

        assert CATEGORIES == cats_before
        assert ATTRS == attrs_before
        assert "custom_noise_db" not in ATTRS
        assert "custom_reversible_flag" not in ATTRS


# ---------------------------------------------------------------------------
# 4. Persistent PKG & Ledger (SQLiteStorage & PostgresStorage)
# ---------------------------------------------------------------------------


class TestStorageAndLedger:
    def test_sqlite_product_crud_and_alias_lookup(self, tmp_path: Path):
        store = SQLiteStorage(tmp_path / "pkg.db")
        try:
            ckey = make_canonical_alias("Bosch", "gsr12v35fc", {"kit": "solo"})
            rec = ProductRecord(
                product_id="prod_test1",
                canonical_key=ckey,
                canonical_name="Bosch GSR 12V-35 FC",
                brand="Bosch",
                model="GSR 12V-35 FC",
                model_normalized="gsr12v35fc",
                category="tools/power_tools",
                gtins=("3165140876643",),
                mpn="06019H3002",
                variant_axes={"kit": "solo"},
            )
            store.upsert_product(rec, [
                ("3165140876643", "gtin"),
                ("06019h3002", "mpn"),
                (ckey or "", "canonical"),
                ("bosch gsr 12v-35 fc solo", "query"),
            ])
            assert store.get_product("prod_test1") is not None
            assert store.find_product(gtins=["3165140876643"]).product_id == "prod_test1"
            assert store.find_product(mpn="06019H3002").product_id == "prod_test1"
            assert store.find_product(canonical_key=ckey).product_id == "prod_test1"
            assert store.find_product(query="  Bosch   GSR 12V-35 FC Solo ").product_id == "prod_test1"
        finally:
            store.close()

    def test_variant_leakage_protection_ac_c7(self, tmp_path: Path):
        store = SQLiteStorage(tmp_path / "variants.db")
        try:
            ckey_128 = make_canonical_alias("Apple", "iphone15pro", {"storage_gb": "128"})
            rec_128 = ProductRecord(
                product_id="prod_ip15_128",
                canonical_key=ckey_128,
                canonical_name="Apple iPhone 15 Pro 128GB",
                brand="Apple",
                model="iPhone 15 Pro",
                model_normalized="iphone15pro",
                category="electronics/smartphones",
                variant_axes={"storage_gb": "128"},
            )
            store.upsert_product(rec_128, [
                (ckey_128 or "", "canonical"),
                ("apple iphone 15 pro", "query"),
            ])
            # Exact / compatible lookup hits
            assert store.find_product(
                query="apple iphone 15 pro",
                required_variant_axes={"storage_gb": "128"},
            ).product_id == "prod_ip15_128"
            # Different variant MUST NOT leak cached 128GB product
            assert store.find_product(
                query="apple iphone 15 pro",
                required_variant_axes={"storage_gb": "256"},
            ) is None
            assert store.find_product(
                canonical_key=ckey_128,
                required_variant_axes={"storage_gb": "256"},
            ) is None
        finally:
            store.close()

    def test_runs_save_get_with_trace_json(self, tmp_path: Path):
        store = SQLiteStorage(tmp_path / "runs.db")
        try:
            trace = {"run_id": "run_abc", "served_from_pkg": False, "rounds": [{"round": 1}]}
            store.save_run(RunRecord(
                run_id="run_abc",
                product_id=None,
                query="Bosch GSR 12V-35 FC",
                mode="standard",
                duration_ms=123,
                cost_usd=0.0,
                verified_count=5,
                conflict_count=1,
                unknown_count=2,
                doc_json="{}",
                trace_json=json.dumps(trace),
            ))
            loaded = store.get_run("run_abc")
            assert loaded is not None
            assert loaded.query == "Bosch GSR 12V-35 FC"
            assert loaded.verified_count == 5
            assert json.loads(loaded.trace_json) == trace
        finally:
            store.close()

    def test_ledger_atomic_delta_merge_concurrent(self, tmp_path: Path):
        store = SQLiteStorage(tmp_path / "ledger.db")
        try:
            n_workers = 8
            updates_per_worker = 25

            def worker(idx: int) -> None:
                l = Ledger()
                for _ in range(updates_per_worker):
                    l.update("example.com", "tools/power_tools", "weight_g", agree=True)
                    if idx % 2 == 0:
                        l.update("example.com", "tools/power_tools", "weight_g", agree=False)
                deltas = l.pop_deltas()
                store.merge_ledger_deltas(deltas)
                assert l.pop_deltas() == {}

            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                list(pool.map(worker, range(n_workers)))

            rows = store.load_ledger("tools/power_tools")
            assert len(rows) == 1
            dom, cat, fld, alpha, beta = rows[0]
            assert (dom, cat, fld) == ("example.com", "tools/power_tools", "weight_g")
            expected_alpha = 1.0 + n_workers * updates_per_worker
            expected_beta = 1.0 + (n_workers // 2) * updates_per_worker
            assert alpha == pytest.approx(expected_alpha)
            assert beta == pytest.approx(expected_beta)

            reloaded = Ledger()
            reloaded.load_entries(rows)
            assert reloaded.weight(dom, cat, fld) == pytest.approx(alpha / (alpha + beta))
        finally:
            store.close()

    def test_query_template_stats_and_extra_key_stats(self, tmp_path: Path):
        store = SQLiteStorage(tmp_path / "stats.db")
        try:
            store.update_query_template_stats([
                ("tpl_datasheet", "tools/power_tools", 3, 5),
                ("tpl_datasheet", "tools/power_tools", 1, 2),
                ("tpl_forum", "tools/power_tools", 0, 4),
            ])
            tpl_stats = store.get_query_template_stats("tools/power_tools")
            assert tpl_stats[0]["template_id"] == "tpl_datasheet"
            assert tpl_stats[0]["hits"] == 4
            assert tpl_stats[0]["attempts"] == 7
            assert tpl_stats[0]["hit_rate"] == pytest.approx(4 / 7)

            now = now_iso()
            store.record_extra_keys([
                ("tools/power_tools", "LED Light", "led_light", "yes", now),
                ("tools/power_tools", "LED Light", "led_light", "true", now),
            ])
            ek = store.get_extra_key_stats("tools/power_tools", min_seen=2)
            assert len(ek) == 1 and ek[0].normalized_key == "led_light" and ek[0].seen_count == 2
        finally:
            store.close()

    def test_postgres_storage_requires_psycopg(self, monkeypatch):
        import builtins

        real_import = builtins.__import__

        def fake_import(name, *args, **kwargs):
            if name == "psycopg":
                raise ImportError("No module named 'psycopg'")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", fake_import)
        with pytest.raises(RuntimeError, match="psycopg"):
            PostgresStorage("postgresql://user:pass@localhost/pte")

    def test_postgres_storage_mock_connect_sql(self):
        executed: list[tuple[str, Any]] = []

        class _MockCursor:
            def __init__(self) -> None:
                self._last_row: Any = None

            def execute(self, sql: str, params: Any = None) -> None:
                executed.append((" ".join(sql.split()), params))
                norm = " ".join(sql.split())
                if norm.startswith("SELECT product_id, canonical_key"):
                    self._last_row = (
                        "prod_pg1",
                        "bosch:gsr12v35fc",
                        "Bosch GSR 12V-35 FC",
                        "Bosch",
                        "GSR 12V-35 FC",
                        "gsr12v35fc",
                        "tools/power_tools",
                        '["3165140876643"]',
                        "06019H3002",
                        "{}",
                        "2026-12-30T00:00:00+00:00",
                        "2026-12-30T00:00:00+00:00",
                    )
                else:
                    self._last_row = None

            def fetchone(self):
                return self._last_row

            def fetchall(self):
                return []

            def close(self) -> None:
                pass

        class _MockConn:
            def cursor(self):
                return _MockCursor()

            def commit(self):
                pass

            def rollback(self):
                pass

            def close(self):
                pass

        store = PostgresStorage("postgresql://u:p@localhost/db", connect_fn=lambda dsn: _MockConn())
        try:
            assert any("CREATE TABLE IF NOT EXISTS products" in sql for sql, _ in executed)
            assert any("CREATE TABLE IF NOT EXISTS ledger_reliability" in sql for sql, _ in executed)
            rec = ProductRecord(
                product_id="prod_pg1",
                canonical_key="bosch:gsr12v35fc",
                canonical_name="Bosch GSR 12V-35 FC",
                brand="Bosch",
                model="GSR 12V-35 FC",
                model_normalized="gsr12v35fc",
                category="tools/power_tools",
                gtins=("3165140876643",),
                mpn="06019H3002",
            )
            saved = store.upsert_product(rec, [("3165140876643", "gtin")])
            assert saved.product_id == "prod_pg1"
            assert any(
                "INSERT INTO products" in sql and "ON CONFLICT(product_id) DO UPDATE" in sql and "%s" in sql
                for sql, _ in executed
            )
            store.merge_ledger_deltas({("a.example", "tools/power_tools", "weight_g"): (2.0, 1.0)})
            assert any(
                "INSERT INTO ledger_reliability" in sql and "EXCLUDED.alpha - 1.0" in sql
                for sql, _ in executed
            )
        finally:
            store.close()


# ---------------------------------------------------------------------------
# 5. E2E PKG-first & refresh mode
# ---------------------------------------------------------------------------


class TestE2EPkgFirstAndRefresh:
    def test_pkg_first_cache_hit_and_refresh_on_demo_fixtures(self, tmp_path: Path):
        _ensure_demo_fixtures()
        store = SQLiteStorage(tmp_path / "pkg.db")
        try:
            fx = FixtureConnector(FIX)
            policy = DomainPolicy.default().with_overrides(tiers=fx.domain_tiers())
            fetcher = Fetcher(tmp_path / "cache", offline=True, local_map=fx.local_map())

            async def run_all():
                async with fetcher:
                    pipe = Pipeline(ConnectorRegistry([fx]), fetcher, policy=policy, storage=store)
                    first = await pipe.run("Bosch GSR 12V-35 FC")

                    t0 = time.monotonic()
                    second = await pipe.run("Bosch GSR 12V-35 FC")
                    elapsed = time.monotonic() - t0

                    refreshed = await pipe.run("Bosch GSR 12V-35 FC", refresh=True)
                    return first, second, elapsed, refreshed

            first, second, elapsed, refreshed = asyncio.run(run_all())

            # First run persists product & runs
            _validate_doc(first)
            assert first.identity["status"] == "resolved"
            assert first.meta.rounds >= 1
            assert first.attributes["max_torque_hard_nm"].status == "verified"

            # Second run is instant PKG cache hit
            _validate_doc(second)
            assert second.meta.rounds == 0
            assert second.meta.pages_fetched == 0
            assert any("pkg_cache_hit" in w for w in second.warnings)
            assert elapsed < 1.0

            # Refresh run executes fresh fetch, keeps verified static fields, updates offers
            _validate_doc(refreshed)
            assert refreshed.meta.mode == "refresh"
            assert refreshed.meta.rounds >= 1
            assert refreshed.attributes["max_torque_hard_nm"].status == "verified"
            assert refreshed.attributes["max_torque_hard_nm"].value == first.attributes["max_torque_hard_nm"].value
            assert isinstance(refreshed.offers, list)
        finally:
            store.close()
