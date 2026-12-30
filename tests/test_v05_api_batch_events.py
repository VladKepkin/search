"""Tests for v0.5: events/run_trace, FastAPI + SSE API, batch runner/exporters, and CLI subcommands."""
from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path
from typing import Any

import httpx
import jsonschema
import openpyxl
import pytest

from pte import cli
from pte.api import ApiConfig, create_app
from pte.batch import (
    BatchConfig,
    BatchItem,
    BatchRowResult,
    BatchRunner,
    build_conflict_report,
    read_batch_bytes,
    read_batch_file,
    summarize_batch,
    write_enriched_xlsx,
)
from pte.connectors import ConnectorRegistry, FixtureConnector
from pte.events import EventSink, PipelineEvent, RunTraceBuilder
from pte.fetch import Fetcher
from pte.pipeline import Pipeline
from pte.policy import DomainPolicy
from pte.storage import SQLiteStorage

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "fixtures" / "demo" / "index.json"
PRODUCT_SCHEMA = json.loads((ROOT / "schema" / "product.schema.json").read_text(encoding="utf-8"))
VALIDATOR = jsonschema.Draft202012Validator(PRODUCT_SCHEMA, format_checker=jsonschema.FormatChecker())


def _parse_sse(text: str) -> list[tuple[str, dict[str, Any]]]:
    """Parse an SSE stream body into (event_type, json_data) tuples."""
    events: list[tuple[str, dict[str, Any]]] = []
    cur_event: str | None = None
    data_lines: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.rstrip("\r")
        if line.startswith(":"):
            continue
        if not line:
            if cur_event and data_lines:
                payload = json.loads("\n".join(data_lines))
                events.append((cur_event, payload))
            cur_event = None
            data_lines = []
            continue
        if line.startswith("event:"):
            cur_event = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            data_lines.append(line.split(":", 1)[1].strip())
    if cur_event and data_lines:
        events.append((cur_event, json.loads("\n".join(data_lines))))
    return events


def _make_api_app(tmp_path: Path, **config_overrides: Any):
    storage = SQLiteStorage(tmp_path / "api.db")
    cfg_kw: dict[str, Any] = {
        "cache_dir": tmp_path / "cache",
        "offline": True,
        "fixtures_path": str(FIX),
        "default_llm_provider": "none",
    }
    cfg_kw.update(config_overrides)
    app = create_app(ApiConfig(**cfg_kw), storage=storage)
    return app, storage


# ---------------------------------------------------------------------------
# 1. PipelineEvent, EventSink & run_trace
# ---------------------------------------------------------------------------

def test_event_sink_sync_async_and_legacy_callbacks():
    async def go():
        sync_events: list[PipelineEvent] = []
        sink_sync = EventSink("run_sync", lambda ev: sync_events.append(ev))
        e1 = await sink_sync.emit("run_started", {"query": "A"}, stage="init")
        e2 = await sink_sync.emit("run_completed", {"ok": True}, stage="done")
        assert e1 is not None and e2 is not None
        assert [ev.seq for ev in sync_events] == [1, 2]
        assert sync_events[0].stage == "init"
        assert json.loads(sync_events[0].to_json())["type"] == "run_started"
        assert sink_sync.callback_errors == 0

        async_events: list[PipelineEvent] = []

        async def _async_cb(ev: PipelineEvent) -> None:
            await asyncio.sleep(0)
            async_events.append(ev)

        sink_async = EventSink("run_async", _async_cb)
        await sink_async.emit("stage_changed", {"stage": "fetch"}, stage="fetch")
        assert len(async_events) == 1
        assert async_events[0].type == "stage_changed"
        assert sink_async.callback_errors == 0

        legacy_events: list[tuple[str, dict[str, Any]]] = []

        def _legacy_cb(kind: str, data: dict[str, Any]) -> None:
            legacy_events.append((kind, data))

        sink_legacy = EventSink("run_leg", _legacy_cb)
        await sink_legacy.emit("page_fetched", {"url": "https://example.com"})
        assert legacy_events == [("page_fetched", {"url": "https://example.com"})]
        assert sink_legacy.callback_errors == 0

    asyncio.run(go())


def test_event_sink_isolates_errors_and_propagates_cancelled():
    async def go():
        def _boom(ev: PipelineEvent) -> None:
            raise RuntimeError("callback failure")

        sink = EventSink("run_err", _boom)
        ev = await sink.emit("run_started", {"query": "X"})
        assert ev is not None
        assert sink.callback_errors == 1

        async def _cancel(ev: PipelineEvent) -> None:
            raise asyncio.CancelledError()

        sink_cancel = EventSink("run_cancel", _cancel)
        with pytest.raises(asyncio.CancelledError):
            await sink_cancel.emit("run_started", {"query": "Y"})

    asyncio.run(go())


def test_pipeline_emits_expected_events_and_populates_run_trace(tmp_path: Path):
    fx = FixtureConnector(FIX)
    policy = DomainPolicy.default().with_overrides(tiers=fx.domain_tiers())
    fetcher = Fetcher(tmp_path / "cache", offline=True, local_map=fx.local_map())
    events: list[PipelineEvent] = []

    async def go():
        async with fetcher:
            pipeline = Pipeline(ConnectorRegistry([fx]), fetcher, policy=policy)
            return await pipeline.run_with_state(
                "Bosch GSR 12V-35 FC",
                use_pkg=False,
                on_event=lambda ev: events.append(ev),
            )

    out, state = asyncio.run(go())
    event_types = [ev.type for ev in events]
    for expected in (
        "run_started",
        "stage_changed",
        "query_dispatched",
        "page_fetched",
        "page_rejected",
        "round_completed",
        "truth_resolved",
        "run_completed",
    ):
        assert expected in event_types, f"missing event {expected} in {event_types}"
    assert event_types[0] == "run_started"
    assert event_types[-1] == "run_completed"
    assert [ev.seq for ev in events] == list(range(1, len(events) + 1))

    trace = state.get("run_trace")
    assert isinstance(trace, dict)
    assert trace["schema_version"] == 1
    assert trace["run_id"] == out.meta.run_id
    assert trace["queries"]
    assert trace["fetched_pages"]
    assert trace["rejected_pages"]
    assert trace["rounds_summary"]


def test_run_trace_builder_serialization():
    tb = RunTraceBuilder("run_123", "Test Product", mode="standard", category="tools/power_tools")
    tb.record_query("Test Product specs", connector="fixture", purpose="discovery", hits=3, round_num=1)
    tb.record_fetched("https://m.example/p", domain="m.example", tier="A", status=200, claims_count=5)
    tb.record_rejected("https://bad.example/p", "sibling", "wrong model", score=0.12)
    tb.record_round(1, {"fetched": 1, "rejected": 1})
    tb.record_judge("core.warranty_months", "abstain", status="conflict", confidence=0.0, candidates_count=2)
    built = tb.build()
    assert built["schema_version"] == 1
    assert built["queries"][0]["hits"] == 3
    assert built["fetched_pages"][0]["domain"] == "m.example"
    assert built["rejected_pages"][0]["reason"] == "sibling"
    assert built["judge_decisions"][0]["decision"] == "abstain"


# ---------------------------------------------------------------------------
# 2. FastAPI + SSE API
# ---------------------------------------------------------------------------

def test_api_health_resolve_pkg_hit_and_explain(tmp_path: Path):
    app, storage = _make_api_app(tmp_path)

    async def go():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            r_health = await client.get("/health")
            assert r_health.status_code == 200
            h = r_health.json()
            assert h["status"] == "ok"
            assert h["categories_count"] >= 10
            raw_health = r_health.text.lower()
            for secret_word in ("api_key", "secret", "password", "token"):
                assert secret_word not in raw_health

            # First resolve: PKG miss
            r1 = await client.post(
                "/resolve",
                json={"query": "Bosch GSR 12V-35 FC", "no_llm": True},
            )
            assert r1.status_code == 200
            assert r1.headers.get("X-PTE-PKG-Hit") == "false"
            run_id_1 = r1.headers.get("X-PTE-Run-Id")
            assert run_id_1
            doc1 = r1.json()
            VALIDATOR.validate(doc1)

            # Second resolve: PKG hit, 0 rounds
            r2 = await client.post(
                "/resolve",
                json={"query": "Bosch GSR 12V-35 FC", "no_llm": True},
            )
            assert r2.status_code == 200
            assert r2.headers.get("X-PTE-PKG-Hit") == "true"
            doc2 = r2.json()
            VALIDATOR.validate(doc2)
            assert doc2["meta"]["rounds"] == 0

            # Explain existing run
            r_exp = await client.get(f"/explain/{run_id_1}")
            assert r_exp.status_code == 200
            exp = r_exp.json()
            for key in ("identity", "fields", "queries", "rejected_pages", "copy_clusters"):
                assert key in exp

            # Explain missing run
            r_404 = await client.get("/explain/run_nonexistent_0000")
            assert r_404.status_code == 404

            # Ledger
            r_led = await client.get("/ledger")
            assert r_led.status_code == 200
            led = r_led.json()
            for key in ("domains", "query_template_stats", "ontology_candidates"):
                assert key in led

    try:
        asyncio.run(go())
    finally:
        storage.close()


def test_api_sse_stream_post_and_get(tmp_path: Path):
    app, storage = _make_api_app(tmp_path)

    async def go():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            r_post = await client.post(
                "/resolve/stream",
                json={"query": "Bosch GSR 12V-35 FC", "use_pkg": False, "no_llm": True},
            )
            assert r_post.status_code == 200
            assert "text/event-stream" in r_post.headers.get("content-type", "")
            ev_post = _parse_sse(r_post.text)
            types_post = [t for t, _ in ev_post]
            assert "run_started" in types_post
            assert "page_fetched" in types_post or "page_rejected" in types_post
            assert types_post[-1] == "result"
            VALIDATOR.validate(ev_post[-1][1]["document"])

            r_get = await client.get(
                "/resolve/stream",
                params={"query": "Bosch GSR 12V-35 FC", "use_pkg": "false", "no_llm": "true"},
            )
            assert r_get.status_code == 200
            assert "text/event-stream" in r_get.headers.get("content-type", "")
            ev_get = _parse_sse(r_get.text)
            types_get = [t for t, _ in ev_get]
            assert "run_started" in types_get
            assert "page_fetched" in types_get or "page_rejected" in types_get
            assert types_get[-1] == "result"
            VALIDATOR.validate(ev_get[-1][1]["document"])

    try:
        asyncio.run(go())
    finally:
        storage.close()


def test_api_ontology_endpoints(tmp_path: Path):
    app, storage = _make_api_app(tmp_path)

    async def go():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            r_root = await client.get("/ontology")
            assert r_root.status_code == 200
            cats = r_root.json()["categories"]
            assert len(cats) >= 10

            r_cat = await client.get("/ontology/tools/power_tools")
            assert r_cat.status_code == 200
            cat_data = r_cat.json()
            assert cat_data["category"] == "tools/power_tools"
            assert "properties" in cat_data

            r_404 = await client.get("/ontology/unknown/cat")
            assert r_404.status_code == 404

    try:
        asyncio.run(go())
    finally:
        storage.close()


def test_api_batch_sync_async_export_and_upload_limit(tmp_path: Path):
    app, storage = _make_api_app(tmp_path, max_upload_bytes=1024, sync_batch_threshold=10)

    async def go():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 1) JSON sync batch -> 200
            r_sync = await client.post(
                "/batch",
                json={"items": [{"query": "Bosch GSR 12V-35 FC"}], "sync": True},
            )
            assert r_sync.status_code == 200
            body = r_sync.json()
            assert body["status"] == "completed"
            assert body["summary"]["total"] == 1
            assert body["summary"]["ok"] == 1

            # 2) Multipart CSV upload async -> 202, poll job, export csv/jsonl/xlsx
            csv_payload = "query\nBosch GSR 12V-35 FC\n".encode("utf-8")
            r_up = await client.post(
                "/batch",
                files={"file": ("items.csv", csv_payload, "text/csv")},
                data={"sync": "false"},
            )
            assert r_up.status_code == 202
            job_id = r_up.json()["job_id"]

            # Wait briefly for background task to complete
            job_status = None
            for _ in range(100):
                r_job = await client.get(f"/batch/{job_id}")
                assert r_job.status_code == 200
                job_status = r_job.json()
                if job_status["status"] in ("completed", "failed"):
                    break
                await asyncio.sleep(0.05)
            assert job_status is not None and job_status["status"] == "completed"
            assert job_status["summary"]["ok"] == 1

            r_csv = await client.get(f"/batch/{job_id}/export", params={"format": "csv"})
            assert r_csv.status_code == 200
            assert "Bosch GSR 12V-35 FC" in r_csv.content.decode("utf-8-sig")

            r_jsonl = await client.get(f"/batch/{job_id}/export", params={"format": "jsonl"})
            assert r_jsonl.status_code == 200
            rows = [json.loads(line) for line in r_jsonl.text.splitlines() if line.strip()]
            assert len(rows) == 1 and rows[0]["status"] == "ok"

            r_xlsx = await client.get(f"/batch/{job_id}/export", params={"format": "xlsx"})
            assert r_xlsx.status_code == 200
            wb = openpyxl.load_workbook(io.BytesIO(r_xlsx.content))
            try:
                assert wb.sheetnames == ["Enriched", "Conflicts & Unknowns", "Summary"]
            finally:
                wb.close()

            # 3) Upload exceeding max_upload_bytes -> 413
            big_csv = ("query\n" + ("Bosch GSR 12V-35 FC\n" * 100)).encode("utf-8")
            assert len(big_csv) > 1024
            r_big = await client.post(
                "/batch",
                files={"file": ("big.csv", big_csv, "text/csv")},
            )
            assert r_big.status_code == 413

    try:
        asyncio.run(go())
    finally:
        storage.close()


# ---------------------------------------------------------------------------
# 3. Batch readers, runner, checkpoint/resume, exporters
# ---------------------------------------------------------------------------

def test_batch_readers_csv_bom_ukrainian_jsonl_and_xlsx(tmp_path: Path):
    # CSV with utf-8-sig BOM and Ukrainian headers
    csv_bytes = "назва,артикул\nBosch GSR 12V-35 FC,06019H3002\n".encode("utf-8-sig")
    csv_items = read_batch_bytes(csv_bytes, "products.csv")
    assert len(csv_items) == 1
    assert csv_items[0].query == "Bosch GSR 12V-35 FC"
    assert csv_items[0].mpn == "06019H3002"

    # JSONL
    jsonl_path = tmp_path / "items.jsonl"
    jsonl_path.write_text(
        json.dumps({"query": "Item 1", "brand": "Bosch"}) + "\n"
        + json.dumps("Item 2") + "\n",
        encoding="utf-8",
    )
    jsonl_items = read_batch_file(jsonl_path)
    assert len(jsonl_items) == 2
    assert jsonl_items[0].brand == "Bosch"
    assert jsonl_items[1].query == "Item 2"

    # XLSX
    xlsx_path = tmp_path / "items.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["назва", "артикул"])
    ws.append(["Makita DDF484", "DDF484Z"])
    wb.save(xlsx_path)
    wb.close()

    xlsx_items = read_batch_file(xlsx_path)
    assert len(xlsx_items) == 1
    assert xlsx_items[0].query == "Makita DDF484"
    assert xlsx_items[0].mpn == "DDF484Z"


def test_batch_runner_concurrency_and_error_isolation():
    items = [
        BatchItem(row_index=0, query="Good 1"),
        BatchItem(row_index=1, query=""),  # empty -> isolated error
        BatchItem(row_index=2, query="Boom"),  # raises -> isolated error
        BatchItem(row_index=3, query="Good 2"),
    ]
    active = 0
    max_active = 0

    async def _resolver(item: BatchItem, cfg: BatchConfig) -> BatchRowResult:
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        try:
            await asyncio.sleep(0.02)
            if item.query == "Boom":
                raise RuntimeError("boom failure")
            return BatchRowResult(
                row_index=item.row_index,
                fingerprint=item.fingerprint(cfg.mode, cfg.category),
                query=item.query,
                status="ok",
                run_id=f"run_{item.row_index}",
            )
        finally:
            active -= 1

    runner = BatchRunner(_resolver, BatchConfig(concurrency=2))
    results, summary = asyncio.run(runner.run(items))

    assert len(results) == 4
    assert [r.status for r in results] == ["ok", "error", "error", "ok"]
    assert summary.ok == 2
    assert summary.errors == 2
    assert max_active <= 2


def test_batch_runner_checkpoint_resume_with_truncated_last_line(tmp_path: Path):
    ckpt = tmp_path / "checkpoint.jsonl"
    items = [
        BatchItem(row_index=0, query="Product 0"),
        BatchItem(row_index=1, query="Product 1"),
        BatchItem(row_index=2, query="Product 2"),
    ]
    # Pre-populate checkpoint: row 0 ok, row 1 error, row 2 truncated JSON line
    ok_row = BatchRowResult(
        row_index=0,
        fingerprint=items[0].fingerprint(),
        query=items[0].query,
        status="ok",
        run_id="run_cached_0",
    )
    err_row = BatchRowResult(
        row_index=1,
        fingerprint=items[1].fingerprint(),
        query=items[1].query,
        status="error",
        error="transient error",
    )
    ckpt.write_text(
        json.dumps(ok_row.to_dict()) + "\n"
        + json.dumps(err_row.to_dict()) + "\n"
        + '{"row_index": 2, "trunc',
        encoding="utf-8",
    )

    called: list[str] = []

    async def _resolver(item: BatchItem, cfg: BatchConfig) -> BatchRowResult:
        called.append(item.query)
        return BatchRowResult(
            row_index=item.row_index,
            fingerprint=item.fingerprint(cfg.mode, cfg.category),
            query=item.query,
            status="ok",
            run_id=f"run_fresh_{item.row_index}",
        )

    runner = BatchRunner(
        _resolver,
        BatchConfig(checkpoint_path=ckpt, resume=True, retry_errors_on_resume=True, concurrency=2),
    )
    results, summary = asyncio.run(runner.run(items))

    assert called == ["Product 1", "Product 2"] or set(called) == {"Product 1", "Product 2"}
    assert "Product 0" not in called
    assert results[0].run_id == "run_cached_0"
    assert results[1].status == "ok" and results[1].run_id == "run_fresh_1"
    assert results[2].status == "ok" and results[2].run_id == "run_fresh_2"
    assert summary.ok == 3
    assert summary.resumed == 1


def test_batch_export_xlsx_formula_injection_and_conflict_report(tmp_path: Path):
    doc = {
        "identity": {"status": "resolved", "confidence": 0.95, "canonical_name": "=cmd|' /C calc'!A0"},
        "core": {
            "warranty_months": {
                "value": None,
                "unit": "months",
                "status": "conflict",
                "confidence": 0.0,
                "candidates": [{"value": 24}, {"value": 36}],
            },
            "color": {"value": None, "status": "unknown", "confidence": 0.0},
        },
        "attributes": {},
        "extra": {},
    }
    results = [
        BatchRowResult(
            row_index=0,
            fingerprint="fp0",
            query="=SUM(1,2)",
            status="ok",
            run_id="run_0",
            conflict_count=1,
            unknown_count=1,
            doc=doc,
        ),
        BatchRowResult(
            row_index=1,
            fingerprint="fp1",
            query="Broken",
            status="error",
            error="timeout",
        ),
    ]
    summary = summarize_batch(results)
    report = build_conflict_report(results, summary)
    assert len(report["conflicts"]) == 1
    assert report["conflicts"][0]["field"] == "core.warranty_months"
    assert len(report["unknowns"]) == 1
    assert report["unknowns"][0]["field"] == "core.color"
    assert len(report["errors"]) == 1

    out_xlsx = write_enriched_xlsx(tmp_path / "out.xlsx", results, summary)
    wb = openpyxl.load_workbook(out_xlsx)
    try:
        assert wb.sheetnames == ["Enriched", "Conflicts & Unknowns", "Summary"]
        ws = wb["Enriched"]
        headers = [cell.value for cell in ws[1]]
        q_idx = headers.index("query") + 1
        name_idx = headers.index("canonical_name") + 1
        assert ws.cell(row=2, column=q_idx).value == "'=SUM(1,2)"
        assert ws.cell(row=2, column=name_idx).value == "'=cmd|' /C calc'!A0"
    finally:
        wb.close()


# ---------------------------------------------------------------------------
# 4. CLI subcommands
# ---------------------------------------------------------------------------

def test_cli_ontology_and_ledger_subcommands(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    # ontology list
    rc = cli.main(["ontology", "list", "--json"])
    assert rc == 0
    out_list = json.loads(capsys.readouterr().out)
    assert len(out_list["categories"]) >= 10

    # ontology show tools/power_tools
    rc = cli.main(["ontology", "show", "tools/power_tools"])
    assert rc == 0
    out_show = json.loads(capsys.readouterr().out)
    assert out_show["category"] == "tools/power_tools"
    assert "properties" in out_show

    # ontology validate
    rc = cli.main(["ontology", "validate"])
    assert rc == 0
    out_val = capsys.readouterr().out
    assert "OK:" in out_val

    # ledger show --db ...
    db_path = tmp_path / "ledger.db"
    st = SQLiteStorage(db_path)
    st.close()
    rc = cli.main(["ledger", "show", "--db", str(db_path)])
    assert rc == 0
    out_led = json.loads(capsys.readouterr().out)
    assert isinstance(out_led, list)
