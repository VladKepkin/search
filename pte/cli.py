"""CLI: python -m pte "Bosch GSR 12V-35 FC" [--offline --fixtures fixtures/demo/index.json] [--json out.json]

Subcommands:
  pte resolve <name> ...   Single-product truth resolution (same as `pte <name> ...`)
  pte batch <file> ...     Batch enrichment from CSV / JSONL / XLSX
  pte serve ...            Start FastAPI HTTP & SSE server
  pte app ...              Launch PTE Workbench desktop/browser app
  pte ontology ...         Inspect, validate, and review ontology candidates
  pte ledger ...           Inspect domain reliability ledger and query stats
  pte mcp ...              Run MCP stdio server
  pte install-mcp ...      Install PTE MCP server into AI clients
  pte uninstall-mcp ...    Remove PTE MCP server from AI clients
  pte install-desktop ...  Install Linux desktop entry and icon
  pte doctor               Inspect Python, PTE, deps, MCP clients, and desktop entry
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import inspect
import io
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from .batch import (
    BatchConfig,
    BatchItem,
    BatchRowResult,
    BatchRunner,
    build_conflict_report,
    count_doc_statuses,
    read_batch_file,
    write_enriched_csv,
    write_enriched_jsonl,
    write_enriched_xlsx,
)
from .calibration import IsotonicCalibrator
from .connectors import ConnectorRegistry, FixtureConnector, build_live_connectors
from .extract.llm import LLMExtractor
from .fetch import Fetcher
from .ontology import (
    OntologyValidationError,
    get_category,
    get_ontology_version,
    list_categories,
    load_ontology,
    schema_for_category,
    suggest_ontology_additions,
)
from .pipeline import Budget, Pipeline
from .policy import DomainPolicy
from .query import detect_brand
from .serialize import to_document
from .storage import create_storage

SUBCOMMANDS = frozenset({
    "mcp",
    "serve",
    "app",
    "batch",
    "ontology",
    "ledger",
    "resolve",
    "install-mcp",
    "uninstall-mcp",
    "install-desktop",
    "doctor",
})

_MODE_BUDGETS = {
    "fast": Budget(max_rounds=1, max_pages=20, max_seconds=8, max_llm_calls=2),
    "standard": Budget(max_llm_calls=8),
    "deep": Budget(max_rounds=8, max_pages=200, max_seconds=300, max_llm_calls=25),
    "refresh": Budget(max_llm_calls=8),
}


def build(args) -> tuple[ConnectorRegistry, Fetcher, DomainPolicy]:
    connectors, fallbacks, local = [], [], {}
    policy = DomainPolicy.from_file(args.policy) if args.policy else DomainPolicy.default()
    fx_tiers = {}
    if args.fixtures:
        fx = FixtureConnector(Path(args.fixtures))
        connectors.append(fx)
        local = fx.local_map()
        fx_tiers = fx.domain_tiers()
    if not args.offline:
        name = getattr(args, "name", "") or ""
        mode = getattr(args, "mode", "standard")
        if mode == "refresh":
            mode = "standard"
        primary, fallbacks = build_live_connectors(
            mode=mode,
            brand=detect_brand(name),
            tier_a=getattr(args, "tier_a", None) or (),
            searxng_url=getattr(args, "searxng_url", None),
        )
        connectors.extend(primary)
    policy = policy.with_overrides(
        tiers=fx_tiers,
        tier_a=getattr(args, "tier_a", None) or (),
        tier_b=getattr(args, "tier_b", None) or (),
    )
    reg = ConnectorRegistry(connectors, fallback_connectors=fallbacks)
    fetcher = Fetcher(
        Path(args.cache),
        offline=args.offline,
        local_map=local,
        http_backend=getattr(args, "http_backend", "httpx"),
        js_fallback=getattr(args, "js_fallback", False),
        pdf_engine=getattr(args, "pdf_engine", "pdfplumber"),
    )
    return reg, fetcher, policy


def _build_pipeline(
    reg,
    fetcher,
    *,
    llm,
    budget,
    policy,
    enable_judge,
    storage=None,
    pkg_ttl=None,
    calibrator=None,
):
    sig = inspect.signature(Pipeline.__init__)
    params = sig.parameters
    kw: dict[str, Any] = {
        "llm": llm,
        "budget": budget,
        "policy": policy,
        "enable_judge": enable_judge,
    }
    if storage is not None and "storage" in params:
        kw["storage"] = storage
    if (pkg_ttl is not None or calibrator is not None) and "config" in params:
        try:
            from .pipeline import PipelineConfig  # type: ignore[attr-defined]
            pcfg_kw: dict[str, Any] = {}
            if pkg_ttl is not None:
                pcfg_kw["pkg_ttl_seconds"] = pkg_ttl
            if calibrator is not None:
                pcfg_kw["calibrator"] = calibrator
            kw["config"] = PipelineConfig(**pcfg_kw)
        except ImportError:
            pass
    return Pipeline(reg, fetcher, **kw)


async def _run_pipeline(pipeline: Pipeline, name: str, *, hints, mode, use_pkg=True, refresh=False, schema=None):
    fn = getattr(pipeline, "run_with_state", None)
    if fn is None:
        out = await pipeline.run(name, hints=hints, mode=mode)
        return out, {}
    sig = inspect.signature(fn)
    params = sig.parameters
    kw: dict[str, Any] = {"hints": hints, "mode": mode}
    if "use_pkg" in params:
        kw["use_pkg"] = use_pkg
    if "refresh" in params:
        kw["refresh"] = refresh
    if "schema" in params and schema is not None:
        kw["schema"] = schema
    return await fn(name, **kw)


def _cmd_resolve(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="pte")
    ap.add_argument("name")
    ap.add_argument("--mode", default="standard", choices=["fast", "standard", "deep", "refresh"])
    ap.add_argument("--offline", action="store_true", help="no network; fixtures + cache only")
    ap.add_argument("--fixtures", help="path to fixture index.json")
    ap.add_argument("--cache", default=os.getenv("PTE_CACHE", ".pte_cache"))
    ap.add_argument("--db", default=os.getenv("PTE_DATABASE_URL"), help="SQLite path or PostgreSQL DSN for PKG/ledger")
    ap.add_argument("--no-pkg", action="store_true", help="disable Product Knowledge Graph cache lookup")
    ap.add_argument("--refresh", action="store_true", help="bypass PKG cache and force fresh resolution")
    ap.add_argument("--pkg-ttl", type=int, default=None, help="PKG cache TTL in seconds")
    ap.add_argument("--schema", help="ad-hoc custom schema (DSL string, JSON/YAML file path, or JSON)")
    ap.add_argument("--suggest-ontology", action="store_true", help="print ontology addition suggestions from storage")
    ap.add_argument("--policy", default=os.getenv("PTE_DOMAIN_POLICY"), help="path to domain policy JSON/TOML/YAML")
    ap.add_argument("--tier-a", nargs="*", help="domains treated as manufacturer/tier A")
    ap.add_argument("--tier-b", nargs="*")
    ap.add_argument("--category")
    ap.add_argument("--json", help="write full output JSON here")
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--llm-provider", help="LLM backend provider (e.g. anthropic, openai, gemini, ollama, agy-acp, claude-cli, auto-sub, none)")
    ap.add_argument("--llm-model", help="LLM model override")
    ap.add_argument("--llm-timeout", type=float, help="LLM request timeout in seconds")
    ap.add_argument("--no-llm", action="store_true", help="disable LLM extraction")
    ap.add_argument("--searxng-url", default=os.getenv("SEARXNG_URL"), help="SearXNG instance base URL")
    ap.add_argument("--http-backend", choices=["httpx", "curl_cffi", "auto"], default="httpx", help="HTTP client backend")
    ap.add_argument("--js-fallback", action="store_true", help="enable Playwright JS rendering fallback for SPA pages")
    ap.add_argument("--pdf-engine", choices=["pdfplumber", "docling", "auto"], default="pdfplumber", help="PDF extraction engine")
    ap.add_argument("--judge", action="store_true", help="adjudicate unresolved field conflicts with LLM judge")
    ap.add_argument("--calibration", default=os.getenv("PTE_CALIBRATION"), help="path to saved IsotonicCalibrator JSON")
    args = ap.parse_args(argv)

    budget = _MODE_BUDGETS[args.mode]
    reg, fetcher, policy = build(args)
    calibrator = None
    if args.calibration:
        cal_p = Path(args.calibration).expanduser()
        if cal_p.is_file():
            calibrator = IsotonicCalibrator.load(cal_p)
    llm = LLMExtractor(
        provider="none" if args.no_llm else args.llm_provider,
        model=args.llm_model,
        timeout=args.llm_timeout,
    )
    storage = None
    if args.db or args.suggest_ontology or not args.no_pkg:
        storage = create_storage(args.db, cache_dir=args.cache)

    try:
        async def go():
            async with fetcher, llm:
                p = _build_pipeline(
                    reg,
                    fetcher,
                    llm=llm,
                    budget=budget,
                    policy=policy,
                    enable_judge=args.judge,
                    storage=storage,
                    pkg_ttl=args.pkg_ttl,
                    calibrator=calibrator,
                )
                return await _run_pipeline(
                    p,
                    args.name,
                    hints={"category": args.category} if args.category else None,
                    mode=args.mode,
                    use_pkg=not args.no_pkg,
                    refresh=args.refresh or (args.mode == "refresh"),
                    schema=args.schema,
                )

        out, _state = asyncio.run(go())
        doc = to_document(out)
        if args.json:
            Path(args.json).write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
        print_summary(out)
        if args.suggest_ontology and storage is not None:
            suggestions = suggest_ontology_additions(storage, category=args.category, min_seen=1, limit=15)
            if suggestions:
                print("\n--- ontology suggestions ---")
                for s in suggestions:
                    unit = f" ({s.inferred_unit})" if s.inferred_unit else ""
                    print(f"  {s.key}: {s.inferred_kind}{unit} seen={s.seen_count} domains={s.domain_count} samples={s.sample_values}")
            else:
                print("\n--- ontology suggestions ---\n  (none)")
        if args.trace:
            print("\n--- trace ---")
            print("\n".join(out.__dict__.get("_trace", [])))
        return 0
    finally:
        if storage is not None:
            try:
                storage.close()
            except Exception:
                pass


def _cmd_serve(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="pte serve")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--db", default=os.getenv("PTE_DATABASE_URL"))
    ap.add_argument("--cache", default=os.getenv("PTE_CACHE", ".pte_cache"))
    ap.add_argument("--policy", default=os.getenv("PTE_DOMAIN_POLICY"))
    ap.add_argument("--ontology-dir", default=os.getenv("PTE_ONTOLOGY_DIR"))
    ap.add_argument("--calibration", default=os.getenv("PTE_CALIBRATION"), help="path to saved IsotonicCalibrator JSON")
    ap.add_argument("--golden-export", default=os.getenv("PTE_GOLDEN_EXPORT"), help="path to golden JSONL export file")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--fixtures")
    ap.add_argument("--searxng-url", default=os.getenv("SEARXNG_URL"))
    ap.add_argument("--http-backend", choices=["httpx", "curl_cffi", "auto"], default="httpx")
    ap.add_argument("--js-fallback", action="store_true")
    ap.add_argument("--pdf-engine", choices=["pdfplumber", "docling", "auto"], default="pdfplumber")
    ap.add_argument("--llm-provider")
    ap.add_argument("--cors-origin", action="append", dest="cors_origins", help="allowed CORS origin (repeatable)")
    ap.add_argument("--max-upload-mb", type=float, default=10.0)
    ap.add_argument("--reload", action="store_true")
    args = ap.parse_args(argv)

    try:
        import uvicorn  # type: ignore[import-untyped]
    except ImportError as exc:
        raise RuntimeError("uvicorn is required for 'pte serve': pip install 'pte[api]'") from exc

    from .api import ApiConfig, create_app

    cfg_kw: dict[str, Any] = {
        "cache_dir": args.cache,
        "db_url": args.db,
        "policy_path": args.policy,
        "ontology_dir": args.ontology_dir,
        "calibration_path": args.calibration,
        "golden_export_path": args.golden_export,
        "offline": args.offline,
        "fixtures_path": args.fixtures,
        "searxng_url": args.searxng_url,
        "http_backend": args.http_backend,
        "js_fallback": args.js_fallback,
        "pdf_engine": args.pdf_engine,
        "default_llm_provider": args.llm_provider,
        "max_upload_bytes": int(args.max_upload_mb * 1024 * 1024),
    }
    if args.cors_origins:
        cfg_kw["cors_origins"] = tuple(args.cors_origins)

    app = create_app(ApiConfig(**cfg_kw))
    uvicorn.run(app, host=args.host, port=args.port, reload=args.reload)
    return 0


def _cmd_batch(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="pte batch")
    ap.add_argument("file", help="input batch file (.csv, .jsonl, .ndjson, .xlsx)")
    ap.add_argument("-o", "--output", help="output file path")
    ap.add_argument("--format", choices=["csv", "jsonl", "xlsx"], default=None, help="output format")
    ap.add_argument("--report", help="write JSON conflict/unknown/error report here")
    ap.add_argument("--checkpoint", help="crash-safe JSONL checkpoint path")
    ap.add_argument("--resume", action="store_true", help="resume from checkpoint file")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--mode", default="standard", choices=["fast", "standard", "deep", "refresh"])
    ap.add_argument("--category")
    ap.add_argument("--schema")
    ap.add_argument("--db", default=os.getenv("PTE_DATABASE_URL"))
    ap.add_argument("--cache", default=os.getenv("PTE_CACHE", ".pte_cache"))
    ap.add_argument("--policy", default=os.getenv("PTE_DOMAIN_POLICY"))
    ap.add_argument("--no-pkg", action="store_true")
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--judge", action="store_true")
    ap.add_argument("--llm-provider")
    ap.add_argument("--llm-model")
    ap.add_argument("--llm-timeout", type=float)
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--fixtures")
    ap.add_argument("--searxng-url", default=os.getenv("SEARXNG_URL"))
    ap.add_argument("--http-backend", choices=["httpx", "curl_cffi", "auto"], default="httpx")
    ap.add_argument("--js-fallback", action="store_true")
    ap.add_argument("--pdf-engine", choices=["pdfplumber", "docling", "auto"], default="pdfplumber")
    ap.add_argument("--row-timeout", type=float, default=None, help="per-row timeout in seconds")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    items = read_batch_file(Path(args.file))
    out_fmt = args.format
    if not out_fmt and args.output:
        ext = Path(args.output).suffix.lower().lstrip(".")
        if ext in ("csv", "jsonl", "xlsx"):
            out_fmt = ext
    if not out_fmt:
        out_fmt = "csv"

    policy = DomainPolicy.from_file(args.policy) if args.policy else DomainPolicy.default()
    fx_local: dict[str, Path] = {}
    if args.fixtures:
        fx_proto = FixtureConnector(Path(args.fixtures))
        fx_local = fx_proto.local_map()
        fx_tiers = fx_proto.domain_tiers()
        if fx_tiers:
            policy = policy.with_overrides(tiers=fx_tiers)

    storage = create_storage(args.db, cache_dir=args.cache)
    bcfg = BatchConfig(
        mode=args.mode,
        category=args.category,
        concurrency=max(1, args.concurrency),
        use_pkg=not args.no_pkg,
        refresh=args.refresh or (args.mode == "refresh"),
        judge=args.judge,
        schema=args.schema,
        checkpoint_path=Path(args.checkpoint) if args.checkpoint else None,
        resume=args.resume,
        row_timeout_sec=args.row_timeout,
    )

    try:
        async def _go():
            fetcher = Fetcher(
                Path(args.cache),
                offline=args.offline,
                local_map=fx_local,
                http_backend=args.http_backend,
                js_fallback=args.js_fallback,
                pdf_engine=args.pdf_engine,
            )
            async with fetcher:
                async def _resolve_item(item: BatchItem, cfg: BatchConfig) -> BatchRowResult:
                    t0 = time.monotonic()
                    eff_mode = (item.mode or cfg.mode or "standard").strip().lower()
                    budget = _MODE_BUDGETS.get(eff_mode, _MODE_BUDGETS["standard"])
                    primary: list[Any] = []
                    fallbacks: list[Any] = []
                    if args.fixtures:
                        primary.append(FixtureConnector(Path(args.fixtures)))
                    if not args.offline:
                        lp, lfb = build_live_connectors(
                            mode="standard" if eff_mode == "refresh" else eff_mode,
                            brand=detect_brand(item.query),
                            searxng_url=args.searxng_url,
                        )
                        primary.extend(lp)
                        fallbacks.extend(lfb)
                    reg = ConnectorRegistry(primary, fallback_connectors=fallbacks)
                    llm = LLMExtractor(
                        provider="none" if args.no_llm else args.llm_provider,
                        model=args.llm_model,
                        timeout=args.llm_timeout,
                    )
                    async with llm:
                        p = _build_pipeline(
                            reg,
                            fetcher,
                            llm=llm,
                            budget=budget,
                            policy=policy,
                            enable_judge=cfg.judge,
                            storage=storage,
                        )
                        out, state = await _run_pipeline(
                            p,
                            item.query,
                            hints=item.to_hints(default_category=cfg.category) or None,
                            mode=eff_mode,
                            use_pkg=cfg.use_pkg,
                            refresh=cfg.refresh or (eff_mode == "refresh"),
                            schema=cfg.schema,
                        )
                    doc = to_document(out)
                    verified, conflict, unknown = count_doc_statuses(doc)
                    return BatchRowResult(
                        row_index=item.row_index,
                        fingerprint=item.fingerprint(default_mode=cfg.mode, default_category=cfg.category),
                        query=item.query,
                        status="ok",
                        run_id=out.meta.run_id,
                        pkg_hit=bool(state.get("served_from_pkg") or state.get("pkg_hit", False)),
                        duration_ms=out.meta.duration_ms or int((time.monotonic() - t0) * 1000),
                        cost_usd=out.meta.cost_usd,
                        verified_count=verified,
                        conflict_count=conflict,
                        unknown_count=unknown,
                        doc=doc,
                        raw_row=dict(item.raw_row),
                    )

                def _progress(done: int, total: int, res: BatchRowResult) -> None:
                    if not args.quiet:
                        tag = "OK" if res.status == "ok" else "ERR"
                        hit = " [PKG]" if res.pkg_hit else ""
                        print(f"[{done}/{total}] {tag}{hit} {res.query} ({res.duration_ms}ms)", file=sys.stderr)

                runner = BatchRunner(_resolve_item, bcfg)
                return await runner.run(items, on_progress=_progress)

        results, summary = asyncio.run(_go())
        if args.output:
            out_path = Path(args.output)
            if out_fmt == "csv":
                write_enriched_csv(out_path, results)
            elif out_fmt == "jsonl":
                write_enriched_jsonl(out_path, results)
            elif out_fmt == "xlsx":
                write_enriched_xlsx(out_path, results, summary)
        if args.report:
            report = build_conflict_report(results, summary)
            rp = Path(args.report)
            rp.parent.mkdir(parents=True, exist_ok=True)
            rp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        if not args.quiet:
            print(
                f"batch done: total={summary.total} ok={summary.ok} errors={summary.errors} "
                f"pkg_hits={summary.pkg_hits} resumed={summary.resumed} wall={summary.wall_time_ms}ms "
                f"cost=${summary.total_cost_usd:.4f}"
            )
        return 0 if summary.errors == 0 else 1
    finally:
        try:
            storage.close()
        except Exception:
            pass


def _cmd_ontology(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="pte ontology")
    sub = ap.add_subparsers(dest="action", required=True)

    p_list = sub.add_parser("list", help="list available ontology categories")
    p_list.add_argument("--json", action="store_true")

    p_show = sub.add_parser("show", help="show schema for a category")
    p_show.add_argument("category")

    p_val = sub.add_parser("validate", help="validate ontology YAML files")
    p_val.add_argument("--dir", dest="ontology_dir", default=os.getenv("PTE_ONTOLOGY_DIR"))

    p_cand = sub.add_parser("candidates", help="suggest new attributes from stored extra keys")
    p_cand.add_argument("--category")
    p_cand.add_argument("--db", default=os.getenv("PTE_DATABASE_URL"))
    p_cand.add_argument("--cache", default=os.getenv("PTE_CACHE", ".pte_cache"))
    p_cand.add_argument("--min-seen", type=int, default=1)
    p_cand.add_argument("--limit", type=int, default=20)
    p_cand.add_argument("--json", action="store_true")

    args = ap.parse_args(argv)
    if args.action == "list":
        cats = list_categories()
        if args.json:
            print(json.dumps({"ontology_version": get_ontology_version(), "categories": cats}, ensure_ascii=False, indent=2))
        else:
            print(f"ontology version: {get_ontology_version()}")
            for c in cats:
                print(f"  {c}")
        return 0

    if args.action == "show":
        cat_def = get_category(args.category)
        if cat_def is None:
            print(f"Category not found: {args.category}", file=sys.stderr)
            return 1
        schema = schema_for_category(cat_def.id)
        schema["extends"] = cat_def.extends
        schema["keywords"] = list(cat_def.keywords)
        schema["discriminative_fields"] = list(cat_def.discriminative_fields)
        print(json.dumps(schema, ensure_ascii=False, indent=2))
        return 0

    if args.action == "validate":
        try:
            reg = load_ontology(args.ontology_dir)
            print(f"OK: ontology v{reg.version} ({len(reg.list_categories())} categories, source={reg.source})")
            return 0
        except OntologyValidationError as exc:
            print(f"INVALID: {exc}", file=sys.stderr)
            return 1

    if args.action == "candidates":
        storage = create_storage(args.db, cache_dir=args.cache)
        try:
            suggestions = suggest_ontology_additions(
                storage, category=args.category, min_seen=args.min_seen, limit=args.limit
            )
            data = [
                {
                    "key": s.key,
                    "category": s.category,
                    "seen_count": s.seen_count,
                    "domain_count": s.domain_count,
                    "inferred_kind": s.inferred_kind,
                    "inferred_unit": s.inferred_unit,
                    "sample_values": s.sample_values,
                    "suggested_spec": s.suggested_spec,
                }
                for s in suggestions
            ]
            if args.json:
                print(json.dumps(data, ensure_ascii=False, indent=2))
            elif not data:
                print("(no ontology candidates)")
            else:
                for s in data:
                    unit = f" ({s['inferred_unit']})" if s["inferred_unit"] else ""
                    print(f"  {s['key']:24s} {s['inferred_kind']}{unit}  seen={s['seen_count']}  domains={s['domain_count']}")
            return 0
        finally:
            try:
                storage.close()
            except Exception:
                pass
    return 1


def _cmd_ledger(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="pte ledger")
    sub = ap.add_subparsers(dest="action", required=True)

    for name, hlp in (
        ("show", "show domain reliability entries"),
        ("templates", "show query template effectiveness stats"),
        ("export", "export ledger entries as JSON or CSV"),
    ):
        sp = sub.add_parser(name, help=hlp)
        sp.add_argument("--db", default=os.getenv("PTE_DATABASE_URL"))
        sp.add_argument("--cache", default=os.getenv("PTE_CACHE", ".pte_cache"))
        sp.add_argument("--category")
        sp.add_argument("--limit", type=int, default=100)
        if name in ("show", "export"):
            sp.add_argument("--domain")
            sp.add_argument("--field")
            sp.add_argument("--min-samples", type=int, default=1)
        if name == "export":
            sp.add_argument("--format", choices=["json", "csv"], default="json")
            sp.add_argument("-o", "--output")

    args = ap.parse_args(argv)
    storage = create_storage(args.db, cache_dir=args.cache)
    try:
        if args.action == "templates":
            rows = storage.get_query_template_stats(category=args.category, limit=args.limit)
            print(json.dumps(rows, ensure_ascii=False, indent=2))
            return 0

        entries = storage.list_ledger_entries(
            domain=args.domain,
            category=args.category,
            field=args.field,
            min_samples=args.min_samples,
            limit=args.limit,
        )
        if args.action == "show":
            print(json.dumps(entries, ensure_ascii=False, indent=2))
            return 0

        # export
        if args.format == "csv":
            cols = sorted({k for row in entries for k in row.keys()}) or ["domain", "category", "field", "alpha", "beta"]
            buf = io.StringIO()
            writer = csv.DictWriter(buf, fieldnames=cols)
            writer.writeheader()
            writer.writerows(entries)
            text = buf.getvalue()
        else:
            text = json.dumps(entries, ensure_ascii=False, indent=2)
        if args.output:
            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(text, encoding="utf-8")
        else:
            print(text)
        return 0
    finally:
        try:
            storage.close()
        except Exception:
            pass


def _expand_mcp_targets(raw_targets: list[str] | None, *, default_mode: str) -> list[str]:
    from .install_mcp import MCP_TARGETS, detect_installed_targets

    requested = raw_targets if raw_targets else [default_mode]
    resolved: list[str] = []
    for item in requested:
        token = item.strip().lower()
        if token == "auto":
            expanded = detect_installed_targets()
        elif token == "all":
            expanded = list(MCP_TARGETS.keys())
        elif token in MCP_TARGETS:
            expanded = [token]
        else:
            supported = ", ".join(["auto", "all", *sorted(MCP_TARGETS)])
            raise ValueError(f"Unknown MCP target: {item!r}. Supported: {supported}")
        for t in expanded:
            if t not in resolved:
                resolved.append(t)
    return resolved


def _cmd_install_mcp(argv: list[str]) -> int:
    from .install_mcp import (
        DEFAULT_SERVER_NAME,
        build_mcp_entry,
        install_mcp_target,
    )

    ap = argparse.ArgumentParser(prog="pte install-mcp")
    ap.add_argument(
        "--target",
        action="append",
        dest="targets",
        help="target client (auto, all, or specific: gemini, antigravity, claude-desktop, claude-code, cursor, codex)",
    )
    ap.add_argument("--name", default=DEFAULT_SERVER_NAME, help="MCP server name in client config")
    ap.add_argument("--searxng-url", default=os.getenv("SEARXNG_URL"), help="SearXNG instance base URL")
    ap.add_argument("--db", default=os.getenv("PTE_DATABASE_URL"), help="Database URL or SQLite path")
    ap.add_argument("--offline", action="store_true", help="Disable live network fetching")
    ap.add_argument("--fixtures", help="Path to fixture index.json")
    ap.add_argument("--print", dest="print_snippet", action="store_true", help="Only print JSON snippet")
    ap.add_argument("--dry-run", action="store_true", help="Preview changes without modifying config files")
    ap.add_argument("--json", dest="as_json", action="store_true", help="Output result as JSON")
    args = ap.parse_args(argv)

    if args.print_snippet:
        entry = build_mcp_entry(
            server_name=args.name,
            searxng_url=args.searxng_url,
            db_url=args.db,
            offline=args.offline,
            fixtures=args.fixtures,
        )
        print(json.dumps({"mcpServers": {args.name: entry}}, indent=2, ensure_ascii=False))
        return 0

    try:
        targets = _expand_mcp_targets(args.targets, default_mode="auto")
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    if not targets:
        payload = {"results": [], "message": "No supported MCP clients detected on this system."}
        if args.as_json:
            print(json.dumps(payload, indent=2, ensure_ascii=False))
        else:
            print(payload["message"])
        return 0

    results = []
    for target in targets:
        res = install_mcp_target(
            target,
            server_name=args.name,
            dry_run=args.dry_run,
            searxng_url=args.searxng_url,
            db_url=args.db,
            offline=args.offline,
            fixtures=args.fixtures,
        )
        results.append(res)

    if args.as_json:
        print(json.dumps({"results": results}, indent=2, ensure_ascii=False))
    else:
        for res in results:
            backup_note = f" (backup: {res['backup_path']})" if res.get("backup_path") else ""
            print(f"{res['label']}: {res['action']} -> {res['config_path']}{backup_note}")
    return 0


def _cmd_uninstall_mcp(argv: list[str]) -> int:
    from .install_mcp import DEFAULT_SERVER_NAME, uninstall_mcp_target

    ap = argparse.ArgumentParser(prog="pte uninstall-mcp")
    ap.add_argument(
        "--target",
        action="append",
        dest="targets",
        help="target client (all, auto, or specific: gemini, antigravity, claude-desktop, claude-code, cursor, codex)",
    )
    ap.add_argument("--name", default=DEFAULT_SERVER_NAME, help="MCP server name in client config")
    ap.add_argument("--dry-run", action="store_true", help="Preview removals without modifying config files")
    ap.add_argument("--json", dest="as_json", action="store_true", help="Output result as JSON")
    args = ap.parse_args(argv)

    try:
        targets = _expand_mcp_targets(args.targets, default_mode="all")
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    results = [
        uninstall_mcp_target(target, server_name=args.name, dry_run=args.dry_run)
        for target in targets
    ]
    if args.as_json:
        print(json.dumps({"results": results}, indent=2, ensure_ascii=False))
    else:
        for res in results:
            backup_note = f" (backup: {res['backup_path']})" if res.get("backup_path") else ""
            print(f"{res['label']}: {res['action']} -> {res['config_path']}{backup_note}")
    return 0


def _cmd_install_desktop(argv: list[str]) -> int:
    from .install_mcp import install_desktop_entry

    ap = argparse.ArgumentParser(prog="pte install-desktop")
    ap.add_argument("--offline", action="store_true", help="Launch Workbench in offline mode")
    ap.add_argument("--fixtures", help="Path to fixture index.json")
    ap.add_argument("--searxng-url", default=os.getenv("SEARXNG_URL"), help="SearXNG instance base URL")
    ap.add_argument("--json", dest="as_json", action="store_true", help="Output result as JSON")
    args = ap.parse_args(argv)

    res = install_desktop_entry(
        offline=args.offline,
        fixtures=args.fixtures,
        searxng_url=args.searxng_url,
    )
    if args.as_json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif not res.get("supported"):
        print(res.get("reason") or "Desktop entry is not supported on this platform.", file=sys.stderr)
        return 1
    else:
        icon_note = f", icon: {res['icon_file']}" if res.get("icon_installed") else ""
        print(f"Installed desktop entry: {res['desktop_file']}{icon_note}")
    return 0


def _cmd_doctor(argv: list[str]) -> int:
    from .install_mcp import run_doctor

    ap = argparse.ArgumentParser(prog="pte doctor")
    ap.add_argument("--json", dest="as_json", action="store_true", help="Output report as JSON")
    args = ap.parse_args(argv)

    report = run_doctor()
    if args.as_json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0

    py = report["python"]
    print(f"PTE: v{report['pte_version']}")
    print(f"Python: {py['version']} ({py['platform']}) - {py['executable']}")

    print("\nOptional dependencies:")
    for group, info in report["optional_deps"].items():
        status = "OK" if info["installed"] else f"missing ({', '.join(info['missing'])})"
        print(f"  {group:10s} {status}")

    print("\nMCP clients:")
    for client in report["mcp_clients"]:
        state = "connected" if client["installed"] else ("detected" if client["detected"] else "not found")
        print(f"  {client['label']:16s} {state:10s} {client['config_path']}")

    desk = report["desktop_entry"]
    print(f"\nDesktop entry: {'installed' if desk['installed'] else 'not installed'} ({desk['path']})")
    return 0


def main(argv=None):
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] in SUBCOMMANDS:
        cmd, rest = raw_argv[0], raw_argv[1:]
        if cmd == "mcp":
            from .mcp_server import main as mcp_main
            return mcp_main(rest)
        if cmd == "serve":
            return _cmd_serve(rest)
        if cmd == "app":
            from .launcher import main as app_main
            return app_main(rest)
        if cmd == "batch":
            return _cmd_batch(rest)
        if cmd == "ontology":
            return _cmd_ontology(rest)
        if cmd == "ledger":
            return _cmd_ledger(rest)
        if cmd == "resolve":
            return _cmd_resolve(rest)
        if cmd == "install-mcp":
            return _cmd_install_mcp(rest)
        if cmd == "uninstall-mcp":
            return _cmd_uninstall_mcp(rest)
        if cmd == "install-desktop":
            return _cmd_install_desktop(rest)
        if cmd == "doctor":
            return _cmd_doctor(rest)
    return _cmd_resolve(raw_argv)


def print_summary(out):
    idn = out.identity
    print(f"identity: {idn['canonical_name']} [{idn['status']} {idn['confidence']:.2f}] mpn={idn['mpn'].value} gtins={idn['gtins'].value}")
    for section in ("core", "attributes", "extra"):
        block = getattr(out, section, None) or {}
        for k, f in block.items():
            v = f"{f.value}{' ' + f.unit if f.unit and f.value is not None else ''}"
            src = f" <- {len(f.sources)} src, {f.resolution.independent_votes if f.resolution else 0} indep" if f.sources else ""
            cand = f" | candidates: {[(c.value, c.score) for c in f.candidates]}" if f.candidates else ""
            print(f"  {section}.{k:24s} {f.status:14s} {f.confidence:.2f}  {v}{src}{cand}")
    if out.unresolved:
        print("unresolved:")
        for u in out.unresolved:
            print(f"  {u.field}: {u.status}: {u.reason}")
    if out.warnings:
        print("warnings:", out.warnings)
    cost = f" cost=${out.meta.cost_usd:.4f}" if out.meta.cost_usd > 0 else ""
    print(f"meta: rounds={out.meta.rounds} pages={out.meta.pages_fetched} domains={out.meta.sources_consulted} {out.meta.duration_ms}ms{cost}")


if __name__ == "__main__":
    sys.exit(main())
