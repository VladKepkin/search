"""Offline deterministic tests for PTE Workbench UI, /runs, HITL /confirm, /export-golden, and /dashboard/metrics."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import jsonschema

from pte.api import ApiConfig, create_app
from pte.connectors import FixtureConnector
from pte.policy import normalize_domain
from pte.storage import SQLiteStorage

ROOT = Path(__file__).resolve().parents[1]
FIXTURES_INDEX = ROOT / "fixtures" / "demo" / "index.json"
PRODUCT_SCHEMA = json.loads((ROOT / "schema" / "product.schema.json").read_text(encoding="utf-8"))
WEB_INDEX = ROOT / "pte" / "web" / "index.html"
BOSCH_QUERY = "Bosch GSR 12V-35 FC"


def _make_app(tmp_path: Path) -> tuple[Any, ApiConfig, SQLiteStorage]:
    db_path = tmp_path / "wb.db"
    export_path = tmp_path / "golden_exports.jsonl"
    cache_dir = tmp_path / "cache"
    storage = SQLiteStorage(db_path)
    cfg = ApiConfig(
        cache_dir=cache_dir,
        offline=True,
        fixtures_path=str(FIXTURES_INDEX),
        golden_export_path=export_path,
        default_llm_provider="none",
    )
    fx = FixtureConnector(FIXTURES_INDEX)
    app = create_app(cfg, storage=storage, connectors=[fx])
    return app, cfg, storage


def _validate_doc(doc: dict[str, Any]) -> None:
    jsonschema.validate(instance=doc, schema=PRODUCT_SCHEMA)


def _client(app: Any) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    )


def test_web_ui_static_serving_and_offline_security(tmp_path: Path) -> None:
    app, _, storage = _make_app(tmp_path)

    async def _run() -> None:
        async with _client(app) as client:
            resp = await client.get("/")
            assert resp.status_code == 200
            assert "text/html" in resp.headers.get("content-type", "")
            assert "PTE Workbench" in resp.text

            import re
            for attr_url in re.findall(r'(?:href|src)="([^"#][^"]*)"', resp.text):
                r_ref = await client.get(attr_url)
                assert r_ref.status_code == 200, f"Asset {attr_url} referenced in index.html returned {r_ref.status_code}"

            static_assets = [
                "/static/app.js",
                "/static/styles.css",
                "/static/charts.js",
                "/static/inspector.js",
                "/static/batch_view.js",
                "/static/api_client.js",
                "/static/favicon.svg",
            ]
            for asset in static_assets:
                r = await client.get(asset)
                assert r.status_code == 200, f"Expected 200 for {asset}, got {r.status_code}"
                assert len(r.content) > 0, f"Empty body for {asset}"

        html = WEB_INDEX.read_text(encoding="utf-8")
        assert "https://" not in html, "index.html must not reference external https:// URLs"
        assert "http://" not in html, "index.html must not reference external http:// URLs"

    try:
        asyncio.run(_run())
    finally:
        storage.close()


def test_runs_listing_and_filtering(tmp_path: Path) -> None:
    app, _, storage = _make_app(tmp_path)

    async def _run() -> None:
        async with _client(app) as client:
            empty = await client.get("/runs")
            assert empty.status_code == 200
            empty_data = empty.json()
            assert empty_data["count"] == 0
            assert empty_data["runs"] == []

            res = await client.post(
                "/resolve",
                json={"query": BOSCH_QUERY, "mode": "standard", "use_pkg": False},
            )
            assert res.status_code == 200
            run_id = res.headers["X-PTE-Run-Id"]
            assert run_id

            listed = await client.get("/runs")
            assert listed.status_code == 200
            data = listed.json()
            assert data["count"] == 1
            item = data["runs"][0]
            assert item["run_id"] == run_id
            assert item["canonical_name"]
            assert item["category"] == "tools/power_tools"

            by_cat = await client.get("/runs", params={"category": "tools/power_tools"})
            assert by_cat.status_code == 200
            assert by_cat.json()["count"] == 1

            by_other_cat = await client.get("/runs", params={"category": "smartphones"})
            assert by_other_cat.status_code == 200
            assert by_other_cat.json()["count"] == 0

            by_q = await client.get("/runs", params={"q": "12V-35"})
            assert by_q.status_code == 200
            assert by_q.json()["count"] == 1

            by_miss = await client.get("/runs", params={"q": "NonExistentModelXYZ"})
            assert by_miss.status_code == 200
            assert by_miss.json()["count"] == 0

    try:
        asyncio.run(_run())
    finally:
        storage.close()


def test_hitl_confirm_pkg_sync_ledger_and_edge_cases(tmp_path: Path) -> None:
    app, _, storage = _make_app(tmp_path)

    async def _run() -> None:
        async with _client(app) as client:
            res = await client.post(
                "/resolve",
                json={"query": BOSCH_QUERY, "mode": "standard", "use_pkg": False},
            )
            assert res.status_code == 200
            run_id = res.headers["X-PTE-Run-Id"]
            doc = res.json()
            _validate_doc(doc)

            warranty = doc["core"]["warranty_months"]
            assert warranty["status"] == "conflict"
            candidates = warranty.get("candidates") or []
            assert len(candidates) >= 2

            # Collect expected primary-candidate domains (excluding secondary context candidates)
            winner_cand = candidates[0]
            winner_domains = {
                normalize_domain(str(u))
                for u in (winner_cand.get("sources") or [])
                if normalize_domain(str(u))
            }
            rejected_primary_domains: set[str] = set()
            secondary_context_only_domains: set[str] = set()
            for cand in candidates[1:]:
                rej_reason = str(cand.get("rejected_reason") or "").lower()
                c_domains = {
                    normalize_domain(str(u))
                    for u in (cand.get("sources") or [])
                    if normalize_domain(str(u))
                }
                if "canonical context is" in rej_reason:
                    secondary_context_only_domains.update(c_domains - winner_domains)
                else:
                    rejected_primary_domains.update(c_domains - winner_domains)
            secondary_context_only_domains -= rejected_primary_domains

            # Snapshot ledger before confirm
            before_ledger = await client.get(
                "/ledger", params={"field": "warranty_months", "min_samples": 1}
            )
            assert before_ledger.status_code == 200
            before_map = {
                (e["domain"], e["category"], e["field"]): (float(e["alpha"]), float(e["beta"]))
                for e in before_ledger.json()["domains"]
            }

            # Edge cases first
            bad_id = await client.post(
                "/runs/bad!id/confirm",
                json={"field": "core.warranty_months", "candidate_index": 0},
            )
            assert bad_id.status_code == 400

            missing_id = await client.post(
                "/runs/run_doesnotexist_123/confirm",
                json={"field": "core.warranty_months", "candidate_index": 0},
            )
            assert missing_id.status_code == 404

            bool_idx = await client.post(
                f"/runs/{run_id}/confirm",
                json={"field": "core.warranty_months", "candidate_index": True},
            )
            assert bool_idx.status_code == 422

            oob_idx = await client.post(
                f"/runs/{run_id}/confirm",
                json={"field": "core.warranty_months", "candidate_index": 999},
            )
            assert oob_idx.status_code == 422

            # Happy-path 1-click HITL confirmation
            confirm = await client.post(
                f"/runs/{run_id}/confirm",
                json={"field": "core.warranty_months", "candidate_index": 0},
            )
            assert confirm.status_code == 200
            cdata = confirm.json()
            updated_field = cdata["updated_field"]
            assert updated_field["status"] == "verified"
            assert updated_field["confidence"] == 0.99
            assert updated_field["resolution"]["method"] == "judge"
            assert len(updated_field["sources"]) >= 1
            _validate_doc(cdata["document"])

            # Verify PKG-first repeat resolve immediately returns the HITL-verified field
            repeat = await client.post(
                "/resolve",
                json={"query": BOSCH_QUERY, "use_pkg": True},
            )
            assert repeat.status_code == 200
            assert repeat.headers.get("X-PTE-PKG-Hit") == "true"
            repeat_doc = repeat.json()
            _validate_doc(repeat_doc)
            assert repeat_doc["core"]["warranty_months"]["status"] == "verified"
            assert repeat_doc["core"]["warranty_months"]["value"] == updated_field["value"]

            # Verify Ledger deltas (+1 alpha winner, +1 beta rejected primary, no penalty for secondary context)
            after_ledger = await client.get(
                "/ledger", params={"field": "warranty_months", "min_samples": 1}
            )
            assert after_ledger.status_code == 200
            after_map = {
                (e["domain"], e["category"], e["field"]): (float(e["alpha"]), float(e["beta"]))
                for e in after_ledger.json()["domains"]
            }

            cat = "tools/power_tools"
            for dom in winner_domains:
                key = (dom, cat, "warranty_months")
                assert key in after_map
                b_alpha, b_beta = before_map.get(key, (1.0, 1.0))
                a_alpha, a_beta = after_map[key]
                assert a_alpha == b_alpha + 1.0
                assert a_beta == b_beta

            for dom in rejected_primary_domains:
                key = (dom, cat, "warranty_months")
                assert key in after_map
                b_alpha, b_beta = before_map.get(key, (1.0, 1.0))
                a_alpha, a_beta = after_map[key]
                assert a_alpha == b_alpha
                assert a_beta == b_beta + 1.0

            for dom in secondary_context_only_domains:
                key = (dom, cat, "warranty_months")
                b_alpha, b_beta = before_map.get(key, (1.0, 1.0))
                a_alpha, a_beta = after_map.get(key, (1.0, 1.0))
                assert a_beta == b_beta, f"Secondary context domain {dom} should not be penalized"

            # Manual value confirmation with no existing sources -> hitl.pte.local SourceRef
            manual = await client.post(
                f"/runs/{run_id}/confirm",
                json={"field": "extra.manual_color", "value": "Blue", "note": "manual check"},
            )
            assert manual.status_code == 200
            mdata = manual.json()
            mfield = mdata["updated_field"]
            assert mfield["value"] == "Blue"
            assert mfield["status"] == "verified"
            assert mfield["confidence"] == 0.99
            assert mfield["resolution"]["method"] == "judge"
            assert any("hitl.pte.local" in str(s.get("url", "")) for s in mfield["sources"])
            _validate_doc(mdata["document"])

    try:
        asyncio.run(_run())
    finally:
        storage.close()


def test_export_golden_append_and_ignores_client_path(tmp_path: Path) -> None:
    app, cfg, storage = _make_app(tmp_path)
    evil_path = tmp_path / "client_supplied_should_not_exist.jsonl"

    async def _run() -> None:
        async with _client(app) as client:
            res = await client.post(
                "/resolve",
                json={"query": BOSCH_QUERY, "mode": "standard", "use_pkg": False},
            )
            assert res.status_code == 200
            run_id = res.headers["X-PTE-Run-Id"]

            exp = await client.post(
                f"/runs/{run_id}/export-golden",
                json={"append": True, "path": str(evil_path), "export_path": str(evil_path)},
            )
            assert exp.status_code == 200
            data = exp.json()
            assert data["appended"] is True
            assert data["export_path"] == str(cfg.golden_export_path)
            assert not evil_path.exists()

            item = data["item"]
            assert item["id"]
            assert item["name"] == BOSCH_QUERY
            assert isinstance(item["expected"], dict)
            assert isinstance(item["expected"]["identity"], dict)
            assert isinstance(item["expected"]["fields"], dict)
            assert len(item["expected"]["fields"]) > 0

            parsed_jsonl = json.loads(data["jsonl"])
            assert parsed_jsonl == item

            export_file = Path(str(cfg.golden_export_path))
            assert export_file.is_file()
            lines = [ln for ln in export_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
            assert len(lines) == 1
            assert json.loads(lines[0]) == item

    try:
        asyncio.run(_run())
    finally:
        storage.close()


def test_dashboard_metrics_and_quality_alias(tmp_path: Path) -> None:
    app, _, storage = _make_app(tmp_path)

    async def _run() -> None:
        async with _client(app) as client:
            res = await client.post(
                "/resolve",
                json={"query": BOSCH_QUERY, "mode": "standard", "use_pkg": False},
            )
            assert res.status_code == 200
            run_id = res.headers["X-PTE-Run-Id"]

            confirm = await client.post(
                f"/runs/{run_id}/confirm",
                json={"field": "core.warranty_months", "candidate_index": 0},
            )
            assert confirm.status_code == 200

            metrics_resp = await client.get("/dashboard/metrics")
            assert metrics_resp.status_code == 200
            metrics = metrics_resp.json()

            quality_resp = await client.get("/quality")
            assert quality_resp.status_code == 200
            quality = quality_resp.json()

            assert metrics == quality

            for key in (
                "totals",
                "domain_reliability",
                "category_coverage",
                "calibration",
                "ontology_candidates",
            ):
                assert key in metrics

            assert metrics["totals"]["runs"] >= 1
            assert metrics["totals"]["products"] >= 1
            assert len(metrics["domain_reliability"]) >= 1
            for dom_entry in metrics["domain_reliability"]:
                assert "tier" in dom_entry
                assert dom_entry["tier"] in ("A", "B", "C", "D", "E")

            assert len(metrics["category_coverage"]) >= 1
            cal = metrics["calibration"]
            assert cal["source"] == "hitl_live"
            assert cal["n_samples"] >= 1
            assert isinstance(cal["bins"], list)
            assert len(cal["bins"]) == 10
            assert isinstance(metrics["ontology_candidates"], list)

    try:
        asyncio.run(_run())
    finally:
        storage.close()
