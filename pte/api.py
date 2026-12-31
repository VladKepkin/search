"""FastAPI HTTP & SSE server for Product Truth Engine."""

import asyncio
import hashlib
import inspect
import json
import re
import time
import uuid
from collections import defaultdict
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .batch import (
    BatchConfig,
    BatchItem,
    BatchRowResult,
    BatchRunner,
    BatchSummary,
    build_conflict_report,
    count_doc_statuses,
    export_batch_bytes,
    read_batch_bytes,
)
from .calibration import IsotonicCalibrator, compute_ece
from .connectors import ConnectorRegistry, FixtureConnector, build_live_connectors
from .events import PipelineEvent
from .extract.llm import LLMExtractor
from .fetch import Fetcher
from .install_mcp import (
    DEFAULT_SERVER_NAME,
    MCP_TARGETS,
    build_mcp_entry,
    get_mcp_status,
    install_mcp_target,
    uninstall_mcp_target,
)
from .models import Output
from .ontology import (
    get_category,
    get_ontology,
    get_ontology_version,
    list_categories,
    schema_for_category,
    suggest_ontology_additions,
)
from .pipeline import Budget, Pipeline, PipelineConfig
from .policy import DomainPolicy, normalize_domain
from .query import detect_brand
from .serialize import to_document
from .storage import PTEStorage, create_storage

WEB_DIR = Path(__file__).resolve().parent / "web"
_HITL_HOST = "hitl.pte.local"
_VALID_SECTIONS = ("core", "attributes", "extra")

_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,64}$")
_DSN_PASS_RE = re.compile(r"(postgres(?:ql)?://[^:/@\s]+:)([^@\s]+)(@)", re.IGNORECASE)
_BEARER_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]{8,}", re.IGNORECASE)
_SK_KEY_RE = re.compile(r"\b(sk-[A-Za-z0-9_\-]{8,})\b")
_QUERY_KEY_RE = re.compile(r"([?&](?:api_?key|key|token|secret)=)([^&\s]+)", re.IGNORECASE)
_ENV_KEY_RE = re.compile(r"\b((?:API_KEY|SECRET|PASSWORD|TOKEN)\s*[:=]\s*)([^\s,;'\"]+)", re.IGNORECASE)

_CHUNK_BYTES = 64 * 1024

_DEFAULT_CORS_ORIGINS: tuple[str, ...] = (
    "http://localhost",
    "http://localhost:3000",
    "http://localhost:5173",
    "http://localhost:8000",
    "http://127.0.0.1",
    "http://127.0.0.1:3000",
    "http://127.0.0.1:5173",
    "http://127.0.0.1:8000",
)

_MODE_BUDGETS: dict[str, Budget] = {
    "fast": Budget(max_rounds=1, max_pages=20, max_seconds=8, max_llm_calls=2),
    "standard": Budget(max_llm_calls=8),
    "deep": Budget(max_rounds=8, max_pages=200, max_seconds=300, max_llm_calls=25),
    "refresh": Budget(max_llm_calls=8),
}

_MEDIA_TYPES = {
    "csv": "text/csv; charset=utf-8",
    "jsonl": "application/x-ndjson; charset=utf-8",
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sanitize_error(err: Exception | str) -> str:
    """Mask secrets, API keys, bearer tokens, and DSN passwords from error messages."""
    text = f"{type(err).__name__}: {err}" if isinstance(err, Exception) else str(err)
    text = _DSN_PASS_RE.sub(r"\1***\3", text)
    text = _BEARER_RE.sub(r"\1***", text)
    text = _SK_KEY_RE.sub("sk-***", text)
    text = _QUERY_KEY_RE.sub(r"\1***", text)
    text = _ENV_KEY_RE.sub(r"\1***", text)
    return text[:500]


def _validate_identifier(value: str, label: str = "id") -> str:
    if not _ID_RE.match(value or ""):
        raise ValueError(f"Invalid {label} format")
    return value


@dataclass
class ApiConfig:
    cache_dir: str | Path = ".pte_cache"
    db_url: str | None = None
    policy_path: str | None = None
    ontology_dir: str | None = None
    calibration_path: str | Path | None = None
    golden_path: str | Path | None = None
    golden_export_path: str | Path | None = None
    offline: bool = False
    fixtures_path: str | None = None
    searxng_url: str | None = None
    http_backend: str = "httpx"
    js_fallback: bool = False
    pdf_engine: str = "pdfplumber"
    default_llm_provider: str | None = None
    default_llm_model: str | None = None
    cors_origins: tuple[str, ...] = _DEFAULT_CORS_ORIGINS
    max_upload_bytes: int = 10 * 1024 * 1024
    max_batch_items: int = 1000
    sync_batch_threshold: int = 10
    default_batch_concurrency: int = 4
    max_batch_concurrency: int = 16
    sse_heartbeat_sec: float = 15.0
    sse_queue_maxsize: int = 256


@dataclass
class BatchJob:
    job_id: str
    status: str = "pending"  # pending | running | completed | failed
    created_at: str = field(default_factory=_utc_now_iso)
    completed_at: str | None = None
    total: int = 0
    done: int = 0
    error: str | None = None
    results: list[BatchRowResult] = field(default_factory=list)
    summary: BatchSummary = field(default_factory=BatchSummary)
    task: asyncio.Task[Any] | None = None

    def to_status_dict(self, *, include_results: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "job_id": self.job_id,
            "status": self.status,
            "created_at": self.created_at,
            "completed_at": self.completed_at,
            "total": self.total,
            "done": self.done,
            "summary": self.summary.to_dict(),
        }
        if self.error:
            payload["error"] = self.error
        if include_results:
            payload["results"] = [r.to_dict() for r in self.results]
            payload["report"] = build_conflict_report(self.results, self.summary)
        return payload


class BatchJobManager:
    """Manages background asyncio.Task instances for asynchronous /batch jobs."""

    def __init__(self) -> None:
        self._jobs: dict[str, BatchJob] = {}

    def create_job(
        self,
        total: int,
        coro_factory: Callable[[BatchJob], Any],
    ) -> BatchJob:
        job_id = "job_" + uuid.uuid4().hex[:12]
        job = BatchJob(job_id=job_id, status="pending", total=total)
        self._jobs[job_id] = job

        async def _run() -> None:
            job.status = "running"
            try:
                await coro_factory(job)
                job.status = "completed"
            except asyncio.CancelledError:
                job.status = "failed"
                job.error = "job cancelled"
                raise
            except Exception as exc:
                job.status = "failed"
                job.error = _sanitize_error(exc)
            finally:
                job.completed_at = _utc_now_iso()

        job.task = asyncio.create_task(_run())
        return job

    def get_job(self, job_id: str) -> BatchJob | None:
        return self._jobs.get(job_id)

    async def shutdown(self) -> None:
        tasks = [j.task for j in self._jobs.values() if j.task is not None and not j.task.done()]
        for t in tasks:
            t.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)


def _format_sse(event_type: str, data: dict[str, Any]) -> str:
    payload = json.dumps(data, ensure_ascii=False, default=str)
    return f"event: {event_type}\ndata: {payload}\n\n"


def _build_pipeline_kwargs(
    *,
    llm: LLMExtractor,
    budget: Budget,
    policy: DomainPolicy,
    enable_judge: bool,
    storage: PTEStorage | None,
    calibrator: Any = None,
) -> dict[str, Any]:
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
    if calibrator is not None and "config" in params:
        kw["config"] = PipelineConfig(calibrator=calibrator)
    return kw


def _safe_json_loads(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def _count_doc_all_statuses(doc: Mapping[str, Any]) -> tuple[int, int, int, int]:
    verified = single_source = conflict = unknown = 0
    for section in ("core", "attributes"):
        block = doc.get(section)
        if not isinstance(block, Mapping):
            continue
        for field_obj in block.values():
            if not isinstance(field_obj, Mapping):
                continue
            status = field_obj.get("status")
            if status == "verified":
                verified += 1
            elif status == "single_source":
                single_source += 1
            elif status == "conflict":
                conflict += 1
            elif status == "unknown":
                unknown += 1
    return verified, single_source, conflict, unknown


def _make_snapshot_hash(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def _is_valid_snapshot(val: Any) -> bool:
    return isinstance(val, str) and val.startswith("sha256:") and len(val) > 10


def _collect_source_index(doc: Mapping[str, Any], trace: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Build URL -> valid SourceRef dict index from document sources and trace fetched_pages."""
    idx: dict[str, dict[str, Any]] = {}
    default_ts = _utc_now_iso()

    for section in _VALID_SECTIONS:
        block = doc.get(section)
        if not isinstance(block, Mapping):
            continue
        for field_obj in block.values():
            if not isinstance(field_obj, Mapping):
                continue
            for src in field_obj.get("sources") or ():
                if not isinstance(src, Mapping):
                    continue
                url = str(src.get("url") or "").strip()
                if not url:
                    continue
                snap = src.get("snapshot")
                if _is_valid_snapshot(snap) and url not in idx:
                    idx[url] = dict(src)

    for page in trace.get("fetched_pages") or ():
        if not isinstance(page, Mapping):
            continue
        url = str(page.get("url") or page.get("final_url") or "").strip()
        if not url or url in idx:
            continue
        snap = page.get("snapshot")
        idx[url] = {
            "url": url,
            "tier": str(page.get("tier") or "C") if str(page.get("tier") or "C") in ("A", "B", "C", "D", "E") else "C",
            "snippet": str(page.get("snippet") or page.get("title") or url)[:400],
            "fetched_at": str(page.get("fetched_at") or default_ts),
            "snapshot": snap if _is_valid_snapshot(snap) else _make_snapshot_hash(url),
        }
    return idx


def _build_golden_item(doc: Mapping[str, Any], run_id: str, query: str) -> dict[str, Any]:
    ident = doc.get("identity") if isinstance(doc.get("identity"), Mapping) else {}
    expected_identity: dict[str, Any] = {}
    mpn_obj = ident.get("mpn")
    mpn_val = mpn_obj.get("value") if isinstance(mpn_obj, Mapping) else mpn_obj
    if mpn_val:
        expected_identity["mpn"] = mpn_val
    gtins_obj = ident.get("gtins")
    gtins_val = gtins_obj.get("value") if isinstance(gtins_obj, Mapping) else gtins_obj
    if isinstance(gtins_val, list) and gtins_val:
        expected_identity["gtins"] = gtins_val

    fields: dict[str, Any] = {}
    for section in ("core", "attributes"):
        block = doc.get(section)
        if not isinstance(block, Mapping):
            continue
        for key, fobj in block.items():
            if not isinstance(fobj, Mapping):
                continue
            status = fobj.get("status")
            val = fobj.get("value")
            if status in ("verified", "single_source") and val is not None:
                fields[f"{section}.{key}"] = val

    slug = re.sub(r"[^a-z0-9]+", "-", (query or run_id).lower()).strip("-")[:48] or run_id
    return {
        "id": f"hitl-{slug}-{run_id[-6:]}",
        "name": query or str(ident.get("canonical_name") or run_id),
        "expected": {
            "identity": expected_identity,
            "fields": fields,
        },
        "note": f"exported from run {run_id}",
    }


def _append_or_update_jsonl(path: Path, item: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    item_id = str(item.get("id") or "")
    new_line = json.dumps(item, ensure_ascii=False)
    lines: list[str] = []
    replaced = False
    if path.is_file():
        for raw in path.read_text(encoding="utf-8").splitlines():
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except Exception:
                lines.append(raw)
                continue
            if item_id and isinstance(parsed, dict) and str(parsed.get("id") or "") == item_id:
                lines.append(new_line)
                replaced = True
            else:
                lines.append(raw)
    if not replaced:
        lines.append(new_line)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


async def _run_pipeline_with_state(
    pipeline: Pipeline,
    name: str,
    *,
    hints: dict[str, Any] | None,
    mode: str,
    use_pkg: bool = True,
    refresh: bool = False,
    schema: Any = None,
    on_event: Callable[[Any], Any] | None = None,
) -> tuple[Any, dict[str, Any]]:
    sig = inspect.signature(pipeline.run_with_state)
    params = sig.parameters
    kw: dict[str, Any] = {"hints": hints, "mode": mode}
    if "use_pkg" in params:
        kw["use_pkg"] = use_pkg
    if "refresh" in params:
        kw["refresh"] = refresh
    if "schema" in params and schema is not None:
        kw["schema"] = schema
    if "on_event" in params and on_event is not None:
        kw["on_event"] = on_event
    return await pipeline.run_with_state(name, **kw)


def _parse_bool_flag(raw: Any, default: bool = False) -> bool:
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    return str(raw).strip().lower() in ("1", "true", "yes", "on")


def create_app(
    config: ApiConfig | None = None,
    *,
    storage: PTEStorage | None = None,
    connectors: Sequence[Any] | None = None,
    fetcher_factory: Callable[[], Fetcher] | None = None,
    llm_factory: Callable[..., LLMExtractor] | None = None,
    policy: DomainPolicy | None = None,
    ontology: Any = None,
) -> Any:
    """Create a configured FastAPI application for Product Truth Engine."""
    try:
        from fastapi import FastAPI, HTTPException, Query, Request
        from fastapi.middleware.cors import CORSMiddleware
        from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
        from fastapi.staticfiles import StaticFiles
    except ImportError as exc:
        raise RuntimeError("FastAPI is required: pip install 'pte[api]'") from exc

    cfg = config or ApiConfig()
    owns_storage = storage is None
    active_storage: PTEStorage = storage if storage is not None else create_storage(cfg.db_url, cache_dir=cfg.cache_dir)
    base_policy: DomainPolicy = policy if policy is not None else (
        DomainPolicy.from_file(cfg.policy_path) if cfg.policy_path else DomainPolicy.default()
    )
    active_ontology = ontology if ontology is not None else get_ontology()
    active_calibrator: IsotonicCalibrator | None = None
    if cfg.calibration_path:
        cal_p = Path(cfg.calibration_path).expanduser()
        if cal_p.is_file():
            active_calibrator = IsotonicCalibrator.load(cal_p)
    job_manager = BatchJobManager()

    # Load fixture map once if configured
    fx_local_map: dict[str, Path] = {}
    fx_tiers: dict[str, str] = {}
    if cfg.fixtures_path:
        fx_proto = FixtureConnector(Path(cfg.fixtures_path))
        fx_local_map = fx_proto.local_map()
        fx_tiers = fx_proto.domain_tiers()
        if fx_tiers:
            base_policy = base_policy.with_overrides(tiers=fx_tiers)

    def _build_fetcher() -> Fetcher:
        if fetcher_factory is not None:
            return fetcher_factory()
        return Fetcher(
            Path(cfg.cache_dir),
            offline=cfg.offline,
            local_map=fx_local_map,
            http_backend=cfg.http_backend,
            js_fallback=cfg.js_fallback,
            pdf_engine=cfg.pdf_engine,
        )

    def _build_registry(product_name: str, mode: str) -> ConnectorRegistry:
        """Create a fresh per-request ConnectorRegistry so registry.failed is never shared."""
        if connectors is not None:
            return ConnectorRegistry(list(connectors))
        primary: list[Any] = []
        fallbacks: list[Any] = []
        if cfg.fixtures_path:
            primary.append(FixtureConnector(Path(cfg.fixtures_path)))
        if not cfg.offline:
            live_p, live_fb = build_live_connectors(
                mode="standard" if mode == "refresh" else mode,
                brand=detect_brand(product_name),
                searxng_url=cfg.searxng_url,
            )
            primary.extend(live_p)
            fallbacks.extend(live_fb)
        return ConnectorRegistry(primary, fallback_connectors=fallbacks)

    def _build_llm(
        provider: str | None = None,
        model: str | None = None,
        no_llm: bool = False,
    ) -> LLMExtractor:
        eff_provider = "none" if no_llm else (provider or cfg.default_llm_provider)
        eff_model = None if no_llm else (model or cfg.default_llm_model)
        if llm_factory is not None:
            return llm_factory(provider=eff_provider, model=eff_model)
        return LLMExtractor(provider=eff_provider, model=eff_model)

    shared_fetcher: Fetcher | None = None

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        nonlocal shared_fetcher
        shared_fetcher = _build_fetcher()
        async with shared_fetcher:
            try:
                yield
            finally:
                await job_manager.shutdown()
                if owns_storage:
                    try:
                        active_storage.close()
                    except Exception:
                        pass
                shared_fetcher = None

    app = FastAPI(
        title="Product Truth Engine API",
        version=get_ontology_version(),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.cors_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _get_fetcher() -> Fetcher:
        return shared_fetcher if shared_fetcher is not None else _build_fetcher()

    async def _execute_single(
        name: str,
        *,
        hints: dict[str, Any] | None = None,
        mode: str = "standard",
        use_pkg: bool = True,
        refresh: bool = False,
        schema: Any = None,
        judge: bool = False,
        llm_provider: str | None = None,
        llm_model: str | None = None,
        no_llm: bool = False,
        on_event: Callable[[Any], Any] | None = None,
    ) -> tuple[dict[str, Any], str, bool]:
        eff_mode = mode if mode in _MODE_BUDGETS else "standard"
        eff_refresh = refresh or (mode == "refresh")
        budget = _MODE_BUDGETS[eff_mode]
        reg = _build_registry(name, eff_mode)
        llm = _build_llm(provider=llm_provider, model=llm_model, no_llm=no_llm)
        fetcher = _get_fetcher()
        p_kw = _build_pipeline_kwargs(
            llm=llm,
            budget=budget,
            policy=base_policy,
            enable_judge=judge,
            storage=active_storage,
            calibrator=active_calibrator,
        )
        pipeline = Pipeline(reg, fetcher, **p_kw)
        if shared_fetcher is not None:
            async with llm:
                out, state = await _run_pipeline_with_state(
                    pipeline,
                    name,
                    hints=hints,
                    mode=eff_mode,
                    use_pkg=use_pkg,
                    refresh=eff_refresh,
                    schema=schema,
                    on_event=on_event,
                )
        else:
            async with fetcher, llm:
                out, state = await _run_pipeline_with_state(
                    pipeline,
                    name,
                    hints=hints,
                    mode=eff_mode,
                    use_pkg=use_pkg,
                    refresh=eff_refresh,
                    schema=schema,
                    on_event=on_event,
                )
        doc = to_document(out)
        run_id = out.meta.run_id
        pkg_hit = bool(state.get("served_from_pkg") or state.get("pkg_hit", False))
        return doc, run_id, pkg_hit

    if WEB_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

    @app.get("/", include_in_schema=False)
    async def root_index() -> Response:
        index_file = WEB_DIR / "index.html"
        if index_file.is_file():
            return FileResponse(index_file, headers={"Cache-Control": "no-cache"})
        return JSONResponse(
            {
                "status": "ok",
                "version": getattr(active_ontology, "version", get_ontology_version()),
            }
        )

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "ontology_version": getattr(active_ontology, "version", get_ontology_version()),
            "offline": cfg.offline,
            "categories_count": len(list_categories()),
        }

    @app.post("/resolve")
    async def resolve_endpoint(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON body: {_sanitize_error(exc)}") from exc

        name = str(body.get("query") or body.get("name") or "").strip()
        if not name:
            raise HTTPException(status_code=422, detail="'query' (or 'name') is required")

        hints: dict[str, Any] = dict(body.get("hints") or {})
        if body.get("category") and "category" not in hints:
            hints["category"] = body["category"]

        mode = str(body.get("mode") or "standard").strip().lower()
        use_pkg = _parse_bool_flag(body.get("use_pkg"), True)
        refresh = _parse_bool_flag(body.get("refresh"), False)
        schema = body.get("schema")
        judge = _parse_bool_flag(body.get("judge"), False)

        try:
            doc, run_id, pkg_hit = await _execute_single(
                name,
                hints=hints or None,
                mode=mode,
                use_pkg=use_pkg,
                refresh=refresh,
                schema=schema,
                judge=judge,
                llm_provider=body.get("llm_provider"),
                llm_model=body.get("llm_model"),
                no_llm=_parse_bool_flag(body.get("no_llm"), False),
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=_sanitize_error(exc)) from exc

        return JSONResponse(
            content=doc,
            headers={
                "X-PTE-Run-Id": run_id,
                "X-PTE-PKG-Hit": "true" if pkg_hit else "false",
            },
        )

    def _make_sse_response(
        request: Request,
        name: str,
        *,
        hints: dict[str, Any] | None,
        mode: str,
        use_pkg: bool,
        refresh: bool,
        schema: Any,
        judge: bool,
        llm_provider: str | None = None,
        llm_model: str | None = None,
        no_llm: bool = False,
    ) -> StreamingResponse:
        async def event_generator() -> AsyncIterator[str]:
            queue: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue(
                maxsize=max(1, cfg.sse_queue_maxsize)
            )

            async def _on_event(ev: Any) -> None:
                if isinstance(ev, PipelineEvent):
                    item = (ev.type, ev.to_dict())
                elif isinstance(ev, tuple) and len(ev) == 2:
                    item = (str(ev[0]), ev[1] if isinstance(ev[1], dict) else {"value": ev[1]})
                else:
                    return
                try:
                    queue.put_nowait(item)
                except asyncio.QueueFull:
                    pass

            async def _producer() -> None:
                try:
                    doc, run_id, pkg_hit = await _execute_single(
                        name,
                        hints=hints,
                        mode=mode,
                        use_pkg=use_pkg,
                        refresh=refresh,
                        schema=schema,
                        judge=judge,
                        llm_provider=llm_provider,
                        llm_model=llm_model,
                        no_llm=no_llm,
                        on_event=_on_event,
                    )
                    await queue.put(("result", {"run_id": run_id, "pkg_hit": pkg_hit, "document": doc}))
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    await queue.put(("error", {"error": _sanitize_error(exc)}))
                finally:
                    await queue.put(None)

            producer_task = asyncio.create_task(_producer())
            try:
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        msg = await asyncio.wait_for(queue.get(), timeout=cfg.sse_heartbeat_sec)
                    except asyncio.TimeoutError:
                        yield ": heartbeat\n\n"
                        continue
                    if msg is None:
                        break
                    ev_type, ev_data = msg
                    yield _format_sse(ev_type, ev_data)
            finally:
                if not producer_task.done():
                    producer_task.cancel()
                    try:
                        await producer_task
                    except (asyncio.CancelledError, Exception):
                        pass

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-transform",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/resolve/stream")
    async def resolve_stream_post(request: Request) -> StreamingResponse:
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON body: {_sanitize_error(exc)}") from exc
        name = str(body.get("query") or body.get("name") or "").strip()
        if not name:
            raise HTTPException(status_code=422, detail="'query' (or 'name') is required")
        hints: dict[str, Any] = dict(body.get("hints") or {})
        if body.get("category") and "category" not in hints:
            hints["category"] = body["category"]
        return _make_sse_response(
            request,
            name,
            hints=hints or None,
            mode=str(body.get("mode") or "standard").strip().lower(),
            use_pkg=_parse_bool_flag(body.get("use_pkg"), True),
            refresh=_parse_bool_flag(body.get("refresh"), False),
            schema=body.get("schema"),
            judge=_parse_bool_flag(body.get("judge"), False),
            llm_provider=body.get("llm_provider"),
            llm_model=body.get("llm_model"),
            no_llm=_parse_bool_flag(body.get("no_llm"), False),
        )

    @app.get("/resolve/stream")
    async def resolve_stream_get(
        request: Request,
        query: str | None = Query(None, min_length=1),
        q: str | None = Query(None, min_length=1),
        mode: str = Query("standard"),
        category: str | None = Query(None),
        use_pkg: bool = Query(True),
        refresh: bool = Query(False),
        judge: bool = Query(False),
        schema: str | None = Query(None),
        no_llm: bool = Query(False),
    ) -> StreamingResponse:
        name = (query or q or "").strip()
        if not name:
            raise HTTPException(status_code=422, detail="'query' or 'q' parameter is required")
        hints = {"category": category} if category else None
        return _make_sse_response(
            request,
            name,
            hints=hints,
            mode=mode.strip().lower(),
            use_pkg=use_pkg,
            refresh=refresh,
            schema=schema,
            judge=judge,
            no_llm=no_llm,
        )

    async def _run_batch_items(
        items: list[BatchItem],
        bcfg: BatchConfig,
        *,
        on_progress: Callable[[int, int, BatchRowResult], Any] | None = None,
    ) -> tuple[list[BatchRowResult], BatchSummary]:
        async def _resolve_item(item: BatchItem, run_cfg: BatchConfig) -> BatchRowResult:
            t0 = time.monotonic()
            fp = item.fingerprint(default_mode=run_cfg.mode, default_category=run_cfg.category)
            eff_mode = (item.mode or run_cfg.mode or "standard").strip().lower()
            hints = item.to_hints(default_category=run_cfg.category)
            doc, run_id, pkg_hit = await _execute_single(
                item.query,
                hints=hints or None,
                mode=eff_mode,
                use_pkg=run_cfg.use_pkg,
                refresh=run_cfg.refresh,
                schema=run_cfg.schema,
                judge=run_cfg.judge,
            )
            verified, conflict, unknown = count_doc_statuses(doc)
            meta = doc.get("meta") if isinstance(doc.get("meta"), Mapping) else {}
            return BatchRowResult(
                row_index=item.row_index,
                fingerprint=fp,
                query=item.query,
                status="ok",
                run_id=run_id,
                pkg_hit=pkg_hit,
                duration_ms=int(meta.get("duration_ms") or (time.monotonic() - t0) * 1000),
                cost_usd=float(meta.get("cost_usd") or 0.0),
                verified_count=verified,
                conflict_count=conflict,
                unknown_count=unknown,
                doc=doc,
                raw_row=dict(item.raw_row),
            )

        runner = BatchRunner(_resolve_item, bcfg)
        return await runner.run(items, on_progress=on_progress)

    @app.post("/batch")
    async def batch_endpoint(request: Request) -> JSONResponse:
        content_type = (request.headers.get("content-type") or "").lower()
        items: list[BatchItem] = []
        mode = "standard"
        category: str | None = None
        concurrency = cfg.default_batch_concurrency
        use_pkg = True
        refresh = False
        judge = False
        schema: Any = None
        sync_flag: bool | None = None

        if "multipart/form-data" in content_type:
            form = await request.form()
            upload = form.get("file")
            if upload is None or not hasattr(upload, "read"):
                raise HTTPException(status_code=422, detail="multipart form requires 'file' field")
            buf = bytearray()
            while True:
                chunk = await upload.read(_CHUNK_BYTES)
                if not chunk:
                    break
                buf.extend(chunk)
                if len(buf) > cfg.max_upload_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Upload exceeds max_upload_bytes ({cfg.max_upload_bytes})",
                    )
            filename = getattr(upload, "filename", "batch.csv") or "batch.csv"
            try:
                items = read_batch_bytes(bytes(buf), filename)
            except RuntimeError as exc:
                raise HTTPException(status_code=501, detail=str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

            mode = str(form.get("mode") or "standard").strip().lower()
            category = str(form.get("category")).strip() if form.get("category") else None
            if form.get("concurrency"):
                concurrency = int(form.get("concurrency"))  # type: ignore[arg-type]
            use_pkg = _parse_bool_flag(form.get("use_pkg"), True)
            refresh = _parse_bool_flag(form.get("refresh"), False)
            judge = _parse_bool_flag(form.get("judge"), False)
            schema = form.get("schema") or None
            if form.get("sync") is not None:
                sync_flag = _parse_bool_flag(form.get("sync"), False)
        else:
            try:
                body = await request.json()
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Invalid JSON body: {_sanitize_error(exc)}") from exc
            raw_items = body.get("items") or body.get("queries") or []
            if not isinstance(raw_items, list):
                raise HTTPException(status_code=422, detail="'items' must be a list")
            for idx, entry in enumerate(raw_items):
                if isinstance(entry, str):
                    items.append(BatchItem(row_index=idx, query=entry.strip(), raw_row={"query": entry}))
                elif isinstance(entry, Mapping):
                    items.append(BatchItem.from_mapping(idx, entry))
                else:
                    raise HTTPException(status_code=422, detail=f"items[{idx}] must be string or object")
            mode = str(body.get("mode") or "standard").strip().lower()
            category = body.get("category")
            if body.get("concurrency") is not None:
                concurrency = int(body["concurrency"])
            use_pkg = _parse_bool_flag(body.get("use_pkg"), True)
            refresh = _parse_bool_flag(body.get("refresh"), False)
            judge = _parse_bool_flag(body.get("judge"), False)
            schema = body.get("schema")
            if body.get("sync") is not None:
                sync_flag = _parse_bool_flag(body.get("sync"), False)

        if not items:
            raise HTTPException(status_code=422, detail="Batch contains no items")
        if len(items) > cfg.max_batch_items:
            raise HTTPException(
                status_code=413,
                detail=f"Batch size {len(items)} exceeds max_batch_items ({cfg.max_batch_items})",
            )

        concurrency = max(1, min(concurrency, cfg.max_batch_concurrency))
        bcfg = BatchConfig(
            mode=mode,
            category=category,
            concurrency=concurrency,
            use_pkg=use_pkg,
            refresh=refresh,
            judge=judge,
            schema=schema,
        )

        run_sync = sync_flag if sync_flag is not None else (len(items) <= cfg.sync_batch_threshold)
        if run_sync:
            results, summary = await _run_batch_items(items, bcfg)
            return JSONResponse(
                status_code=200,
                content={
                    "status": "completed",
                    "summary": summary.to_dict(),
                    "results": [r.to_dict() for r in results],
                    "report": build_conflict_report(results, summary),
                },
            )

        async def _job_coro(job: BatchJob) -> None:
            def _progress(done: int, _total: int, res: BatchRowResult) -> None:
                job.done = done
                job.results.append(res)

            results, summary = await _run_batch_items(items, bcfg, on_progress=_progress)
            job.results = results
            job.summary = summary
            job.done = len(results)

        job = job_manager.create_job(len(items), _job_coro)
        return JSONResponse(
            status_code=202,
            content={
                "job_id": job.job_id,
                "status": job.status,
                "total": job.total,
            },
        )

    @app.get("/batch/{job_id}")
    async def get_batch_job(job_id: str, include_results: bool = Query(True)) -> dict[str, Any]:
        try:
            _validate_identifier(job_id, "job_id")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        job = job_manager.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Batch job '{job_id}' not found")
        return job.to_status_dict(include_results=include_results)

    @app.get("/batch/{job_id}/export")
    async def export_batch_job(
        job_id: str,
        format: str = Query("csv"),
        partial: bool = Query(False),
    ) -> Response:
        try:
            _validate_identifier(job_id, "job_id")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        job = job_manager.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Batch job '{job_id}' not found")
        if job.status != "completed" and not partial:
            raise HTTPException(
                status_code=409,
                detail=f"Batch job '{job_id}' is '{job.status}'. Pass partial=true to export partial results.",
            )
        fmt = format.strip().lower()
        if fmt == "ndjson":
            fmt = "jsonl"
        if fmt not in _MEDIA_TYPES:
            raise HTTPException(status_code=400, detail=f"Unsupported format '{fmt}'. Use csv, jsonl, or xlsx.")
        try:
            data = export_batch_bytes(job.results, job.summary, fmt)
        except RuntimeError as exc:
            raise HTTPException(status_code=501, detail=str(exc)) from exc
        return Response(
            content=data,
            media_type=_MEDIA_TYPES[fmt],
            headers={"Content-Disposition": f'attachment; filename="{job_id}.{fmt}"'},
        )

    @app.get("/runs")
    async def list_runs_endpoint(
        limit: int = Query(30, ge=1, le=200),
        category: str | None = Query(None),
        q: str | None = Query(None),
    ) -> dict[str, Any]:
        records = active_storage.list_runs(category=category, query_substr=q, limit=limit)
        runs_out: list[dict[str, Any]] = []
        for rec in records:
            doc = _safe_json_loads(rec.doc_json)
            trace = _safe_json_loads(rec.trace_json)
            ident = doc.get("identity") if isinstance(doc.get("identity"), Mapping) else {}
            v_cnt, ss_cnt, c_cnt, u_cnt = _count_doc_all_statuses(doc)
            cat_val = str(ident.get("category") or trace.get("category") or "generic")
            runs_out.append(
                {
                    "run_id": rec.run_id,
                    "product_id": rec.product_id,
                    "query": rec.query,
                    "canonical_name": str(ident.get("canonical_name") or rec.query),
                    "category": cat_val,
                    "mode": rec.mode,
                    "verified_count": v_cnt if doc else rec.verified_count,
                    "single_source_count": ss_cnt,
                    "conflict_count": c_cnt if doc else rec.conflict_count,
                    "unknown_count": u_cnt if doc else rec.unknown_count,
                    "duration_ms": rec.duration_ms,
                    "cost_usd": rec.cost_usd,
                    "served_from_pkg": bool(trace.get("served_from_pkg", False)),
                    "created_at": rec.created_at,
                }
            )
        return {"runs": runs_out, "count": len(runs_out)}

    @app.post("/runs/{run_id}/confirm")
    async def confirm_run_field(run_id: str, request: Request) -> dict[str, Any]:
        try:
            _validate_identifier(run_id, "run_id")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        rec = active_storage.get_run(run_id)
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")

        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON body: {_sanitize_error(exc)}") from exc
        if not isinstance(body, Mapping):
            raise HTTPException(status_code=422, detail="JSON body must be an object")

        raw_field = str(body.get("field") or "").strip()
        if "." not in raw_field:
            raise HTTPException(status_code=422, detail="'field' must be formatted as '<section>.<key>'")
        section, key = raw_field.split(".", 1)
        section = section.strip()
        key = key.strip()
        if section not in _VALID_SECTIONS or not key:
            raise HTTPException(
                status_code=422,
                detail="'field' section must be one of core, attributes, extra with a non-empty key",
            )
        full_field = f"{section}.{key}"

        has_cand_idx = "candidate_index" in body and body.get("candidate_index") is not None
        has_value = "value" in body
        if not has_cand_idx and not has_value:
            raise HTTPException(
                status_code=422,
                detail="Either 'candidate_index' or 'value' must be provided",
            )

        doc = _safe_json_loads(rec.doc_json)
        trace = _safe_json_loads(rec.trace_json)
        block = doc.setdefault(section, {})
        if not isinstance(block, dict):
            raise HTTPException(status_code=500, detail=f"Document section '{section}' is malformed")

        existing = block.get(key) if isinstance(block.get(key), Mapping) else {}
        candidates = list(existing.get("candidates") or [])
        old_value = existing.get("value")
        old_status = existing.get("status")
        old_confidence = float(existing.get("confidence") or 0.0)

        cand_idx: int | None = None
        chosen_cand: Mapping[str, Any] | None = None
        if has_cand_idx:
            raw_idx = body.get("candidate_index")
            if isinstance(raw_idx, bool) or not isinstance(raw_idx, int):
                raise HTTPException(status_code=422, detail="'candidate_index' must be an integer")
            if raw_idx < 0 or raw_idx >= len(candidates):
                raise HTTPException(
                    status_code=422,
                    detail=f"candidate_index {raw_idx} out of range (0..{max(0, len(candidates) - 1)})",
                )
            cand_idx = raw_idx
            chosen_cand = candidates[raw_idx] if isinstance(candidates[raw_idx], Mapping) else None
            chosen_value = chosen_cand.get("value") if chosen_cand is not None else None
            chosen_unit = body.get("unit") if "unit" in body else (chosen_cand.get("unit") if chosen_cand else existing.get("unit"))
            chosen_urls = [str(u).strip() for u in (chosen_cand.get("sources") or []) if str(u).strip()] if chosen_cand else []
        else:
            chosen_value = body.get("value")
            chosen_unit = body.get("unit") if "unit" in body else existing.get("unit")
            raw_urls = body.get("sources")
            if isinstance(raw_urls, list):
                chosen_urls = [str(u).strip() for u in raw_urls if str(u).strip()]
            else:
                chosen_urls = [
                    str(s.get("url")).strip()
                    for s in (existing.get("sources") or [])
                    if isinstance(s, Mapping) and s.get("url")
                ]

        now_ts = _utc_now_iso()
        src_index = _collect_source_index(doc, trace)
        reconstructed_sources: list[dict[str, Any]] = []
        seen_urls: set[str] = set()
        for url in chosen_urls:
            if url in seen_urls:
                continue
            seen_urls.add(url)
            if url in src_index:
                reconstructed_sources.append(dict(src_index[url]))
            else:
                dom = normalize_domain(url)
                reconstructed_sources.append(
                    {
                        "url": url,
                        "tier": base_policy.tier_for(dom) if dom else "C",
                        "snippet": f"Human-confirmed value: {chosen_value}",
                        "fetched_at": now_ts,
                        "snapshot": _make_snapshot_hash(f"{run_id}:{full_field}:{url}:{chosen_value}"),
                    }
                )

        if not reconstructed_sources:
            hitl_url = f"https://{_HITL_HOST}/runs/{run_id}/{section}/{key}"
            reconstructed_sources.append(
                {
                    "url": hitl_url,
                    "tier": "A",
                    "snippet": f"Human-confirmed value: {chosen_value}",
                    "fetched_at": now_ts,
                    "snapshot": _make_snapshot_hash(f"{run_id}:{full_field}:{chosen_value}:{now_ts}"),
                }
            )

        judge_reason = str(body.get("reason") or "Confirmed by human reviewer (HITL)")
        updated_field_data: dict[str, Any] = {
            **dict(existing),
            "value": chosen_value,
            "raw": [str(chosen_value)] if chosen_value is not None else [],
            "status": "verified",
            "confidence": 0.99,
            "sources": reconstructed_sources,
            "resolution": {
                "method": "judge",
                "independent_votes": max(1, len(reconstructed_sources)),
                "margin": 1.0,
                "constraints_checked": list((existing.get("resolution") or {}).get("constraints_checked") or []),
                "judge_reason": judge_reason,
            },
        }
        if chosen_unit is not None:
            updated_field_data["unit"] = chosen_unit
        else:
            updated_field_data.pop("unit", None)

        block[key] = updated_field_data

        # Clear unresolved entry for this field
        if isinstance(doc.get("unresolved"), list):
            doc["unresolved"] = [
                u
                for u in doc["unresolved"]
                if not (isinstance(u, Mapping) and str(u.get("field") or "") in (full_field, key))
            ]

        # Record HITL confirmation in trace
        confirmations = trace.setdefault("hitl_confirmations", [])
        if isinstance(confirmations, list):
            confirmations.append(
                {
                    "field": full_field,
                    "candidate_index": cand_idx,
                    "old_value": old_value,
                    "old_status": old_status,
                    "old_confidence": old_confidence,
                    "new_value": chosen_value,
                    "unit": chosen_unit,
                    "confirmed_at": now_ts,
                    "correct": bool(old_value == chosen_value),
                }
            )

        try:
            validated_out = Output.model_validate(doc)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Updated document failed validation: {_sanitize_error(exc)}") from exc

        final_doc = to_document(validated_out)
        v_cnt, _ss_cnt, c_cnt, u_cnt = _count_doc_all_statuses(final_doc)
        final_doc_json = json.dumps(final_doc, ensure_ascii=False)
        final_trace_json = json.dumps(trace, ensure_ascii=False, default=str)

        active_storage.update_run_doc(
            run_id,
            final_doc_json,
            verified_count=v_cnt,
            conflict_count=c_cnt,
            unknown_count=u_cnt,
            trace_json=final_trace_json,
        )

        # Keep PKG product and its latest_run synchronized for PKG-first reads
        if rec.product_id:
            prod = active_storage.get_product(rec.product_id)
            if prod is not None:
                refreshed_prod = prod.__class__(
                    product_id=prod.product_id,
                    canonical_key=prod.canonical_key,
                    canonical_name=prod.canonical_name,
                    brand=prod.brand,
                    model=prod.model,
                    model_normalized=prod.model_normalized,
                    category=prod.category,
                    gtins=prod.gtins,
                    mpn=prod.mpn,
                    variant_axes=dict(prod.variant_axes),
                    created_at=prod.created_at,
                    updated_at=now_ts,
                )
                active_storage.upsert_product(refreshed_prod, ())
            latest_runs = active_storage.list_runs(product_id=rec.product_id, limit=1)
            if latest_runs and latest_runs[0].run_id != run_id:
                latest_rec = latest_runs[0]
                latest_doc = _safe_json_loads(latest_rec.doc_json)
                latest_block = latest_doc.setdefault(section, {})
                if isinstance(latest_block, dict):
                    latest_block[key] = final_doc[section][key]
                    if isinstance(latest_doc.get("unresolved"), list):
                        latest_doc["unresolved"] = [
                            u
                            for u in latest_doc["unresolved"]
                            if not (isinstance(u, Mapping) and str(u.get("field") or "") in (full_field, key))
                        ]
                    try:
                        latest_validated = Output.model_validate(latest_doc)
                        latest_final = to_document(latest_validated)
                        lv, _lss, lc, lu = _count_doc_all_statuses(latest_final)
                        active_storage.update_run_doc(
                            latest_rec.run_id,
                            json.dumps(latest_final, ensure_ascii=False),
                            verified_count=lv,
                            conflict_count=lc,
                            unknown_count=lu,
                        )
                    except Exception:
                        pass

        # Update Ledger with short field key (e.g. "warranty_months")
        ident = final_doc.get("identity") if isinstance(final_doc.get("identity"), Mapping) else {}
        cat = str(ident.get("category") or trace.get("category") or "generic")
        deltas: dict[tuple[str, str, str], list[float]] = {}

        chosen_domains: set[str] = set()
        for src in reconstructed_sources:
            dom = normalize_domain(str(src.get("url") or ""))
            if not dom or dom == _HITL_HOST:
                continue
            chosen_domains.add(dom)
            entry = deltas.setdefault((dom, cat, key), [0.0, 0.0])
            entry[0] += 1.0

        rejected_domains: set[str] = set()
        for i, cand in enumerate(candidates):
            if cand_idx is not None and i == cand_idx:
                continue
            if not isinstance(cand, Mapping):
                continue
            if cand_idx is None and cand.get("value") == chosen_value:
                continue
            rej_reason = str(cand.get("rejected_reason") or "").lower()
            if "canonical context is" in rej_reason:
                continue
            for url in cand.get("sources") or []:
                dom = normalize_domain(str(url))
                if not dom or dom == _HITL_HOST or dom in chosen_domains or dom in rejected_domains:
                    continue
                rejected_domains.add(dom)
                entry = deltas.setdefault((dom, cat, key), [0.0, 0.0])
                entry[1] += 1.0

        delta_tuples = {k: (v[0], v[1]) for k, v in deltas.items() if v[0] or v[1]}
        if delta_tuples:
            active_storage.merge_ledger_deltas(delta_tuples)

        ledger_deltas_out = [
            {"domain": dom, "category": c, "field": f, "d_alpha": da, "d_beta": db}
            for (dom, c, f), (da, db) in delta_tuples.items()
        ]
        return {
            "run_id": run_id,
            "product_id": rec.product_id,
            "field": full_field,
            "updated_field": final_doc[section][key],
            "ledger_deltas": ledger_deltas_out,
            "document": final_doc,
        }

    @app.post("/runs/{run_id}/export-golden")
    async def export_golden_endpoint(run_id: str, request: Request) -> dict[str, Any]:
        try:
            _validate_identifier(run_id, "run_id")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        rec = active_storage.get_run(run_id)
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")

        append_flag = False
        try:
            raw_body = await request.body()
            if raw_body:
                parsed_body = json.loads(raw_body)
                if isinstance(parsed_body, Mapping):
                    append_flag = _parse_bool_flag(parsed_body.get("append"), False)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON body: {_sanitize_error(exc)}") from exc

        doc = _safe_json_loads(rec.doc_json)
        item = _build_golden_item(doc, rec.run_id, rec.query)
        jsonl_line = json.dumps(item, ensure_ascii=False)
        export_path: Path | None = None
        if append_flag:
            export_path = (
                Path(cfg.golden_export_path).expanduser()
                if cfg.golden_export_path
                else Path(cfg.cache_dir) / "golden_exports.jsonl"
            )
            _append_or_update_jsonl(export_path, item)
        return {
            "run_id": rec.run_id,
            "item": item,
            "jsonl": jsonl_line,
            "appended": bool(append_flag),
            "export_path": str(export_path) if export_path is not None else None,
        }

    def _build_dashboard_metrics() -> dict[str, Any]:
        raw_totals = active_storage.get_dashboard_totals()
        totals = {
            **raw_totals,
            "runs": raw_totals.get("runs_count", 0),
            "products": raw_totals.get("products_count", 0),
        }

        # Aggregate domain reliability by (domain, category) summing deltas above Beta(1,1) prior
        ledger_entries = active_storage.list_ledger_entries(min_samples=0, limit=1000)
        dom_agg: dict[tuple[str, str], list[float]] = defaultdict(lambda: [0.0, 0.0])
        for entry in ledger_entries:
            dom = str(entry.get("domain") or "")
            cat = str(entry.get("category") or "generic")
            agree = max(0.0, float(entry.get("alpha", 1.0)) - 1.0)
            disagree = max(0.0, float(entry.get("beta", 1.0)) - 1.0)
            dom_agg[(dom, cat)][0] += agree
            dom_agg[(dom, cat)][1] += disagree

        domain_reliability: list[dict[str, Any]] = []
        for (dom, cat), (agree, disagree) in dom_agg.items():
            alpha = 1.0 + agree
            beta = 1.0 + disagree
            samples = int(round(agree + disagree))
            domain_reliability.append(
                {
                    "domain": dom,
                    "category": cat,
                    "tier": base_policy.tier_for(dom),
                    "alpha": round(alpha, 3),
                    "beta": round(beta, 3),
                    "agree": round(agree, 3),
                    "disagree": round(disagree, 3),
                    "samples": samples,
                    "reliability": round(alpha / (alpha + beta), 4) if (alpha + beta) > 0 else 0.5,
                }
            )
        domain_reliability.sort(key=lambda r: (r["samples"], r["reliability"]), reverse=True)

        # Category coverage + live HITL calibration collection
        runs = active_storage.list_runs(limit=200)
        cat_cov: dict[str, dict[str, int]] = defaultdict(
            lambda: {"verified": 0, "single_source": 0, "conflict": 0, "unknown": 0, "runs": 0}
        )
        live_confs: list[float] = []
        live_outs: list[int] = []
        for rec in runs:
            doc = _safe_json_loads(rec.doc_json)
            trace = _safe_json_loads(rec.trace_json)
            ident = doc.get("identity") if isinstance(doc.get("identity"), Mapping) else {}
            cat = str(ident.get("category") or trace.get("category") or "generic")
            v, ss, c, u = _count_doc_all_statuses(doc)
            bucket = cat_cov[cat]
            bucket["verified"] += v
            bucket["single_source"] += ss
            bucket["conflict"] += c
            bucket["unknown"] += u
            bucket["runs"] += 1
            for hc in trace.get("hitl_confirmations") or ():
                if isinstance(hc, Mapping) and "old_confidence" in hc:
                    live_confs.append(float(hc.get("old_confidence") or 0.0))
                    live_outs.append(1 if hc.get("correct") else 0)

        category_coverage = [
            {"category": cat, **counts}
            for cat, counts in sorted(cat_cov.items(), key=lambda kv: kv[1]["runs"], reverse=True)
        ]

        # 3-level calibration fallback: calibrator -> live HITL -> empty 10 bins
        if active_calibrator is not None and active_calibrator.is_fitted:
            bins_list = [b.to_dict() for b in (active_calibrator.bins or compute_ece([], [], n_bins=10).bins)]
            calibration: dict[str, Any] = {
                "source": "calibrator",
                "ece": round(active_calibrator.ece_after, 6),
                "mce": round(active_calibrator.mce_after, 6),
                "brier_score": round(active_calibrator.brier_after, 6),
                "n_samples": int(active_calibrator.n_samples),
                "bins": bins_list,
            }
        elif live_confs:
            rep = compute_ece(live_confs, live_outs, n_bins=10)
            calibration = {"source": "hitl_live", **rep.to_dict()}
        else:
            rep = compute_ece([], [], n_bins=10)
            calibration = {"source": "empty", **rep.to_dict()}

        suggestions = suggest_ontology_additions(active_storage, min_seen=1, limit=25)
        ontology_candidates = [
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

        return {
            "totals": totals,
            "domain_reliability": domain_reliability,
            "category_coverage": category_coverage,
            "calibration": calibration,
            "ontology_candidates": ontology_candidates,
        }

    @app.get("/dashboard/metrics")
    async def dashboard_metrics_endpoint() -> dict[str, Any]:
        return _build_dashboard_metrics()

    @app.get("/quality")
    async def quality_alias_endpoint() -> dict[str, Any]:
        return _build_dashboard_metrics()

    @app.get("/explain/{run_id}")
    async def explain_run(run_id: str) -> dict[str, Any]:
        try:
            _validate_identifier(run_id, "run_id")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        rec = active_storage.get_run(run_id)
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
        doc = json.loads(rec.doc_json or "{}")
        trace = json.loads(rec.trace_json or "{}")
        fields: dict[str, Any] = {}
        for section in ("core", "attributes"):
            block = doc.get(section)
            if isinstance(block, Mapping):
                for k, v in block.items():
                    fields[f"{section}.{k}"] = v
        return {
            "run_id": rec.run_id,
            "product_id": rec.product_id,
            "query": rec.query,
            "mode": rec.mode,
            "duration_ms": rec.duration_ms,
            "cost_usd": rec.cost_usd,
            "served_from_pkg": bool(trace.get("served_from_pkg", False)),
            "identity": doc.get("identity", {}),
            "fields": fields,
            "extra": doc.get("extra", {}),
            "queries": trace.get("queries", []),
            "fetched_pages": trace.get("fetched_pages", []),
            "rejected_pages": trace.get("rejected_pages", []),
            "copy_clusters": trace.get("copy_clusters", {}),
            "rounds_summary": trace.get("rounds_summary", []),
            "judge_decisions": trace.get("judge_decisions", []),
            "unresolved": doc.get("unresolved", []),
            "meta": doc.get("meta", {}),
            "created_at": rec.created_at,
            "warnings": trace.get("warnings", doc.get("warnings", [])),
        }

    @app.get("/ledger")
    async def get_ledger(
        domain: str | None = Query(None),
        category: str | None = Query(None),
        field: str | None = Query(None),
        min_samples: int = Query(1, ge=1),
        limit: int = Query(100, ge=1, le=1000),
    ) -> dict[str, Any]:
        raw_domains = active_storage.list_ledger_entries(
            domain=domain,
            category=category,
            field=field,
            min_samples=min_samples,
            limit=limit,
        )
        domains = [
            {**d, "tier": base_policy.tier_for(str(d.get("domain") or ""))}
            for d in raw_domains
        ]
        template_stats = active_storage.get_query_template_stats(category=category, limit=limit)
        suggestions = suggest_ontology_additions(active_storage, category=category, min_seen=min_samples, limit=limit)
        ontology_candidates = [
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
        return {
            "domains": domains,
            "query_template_stats": template_stats,
            "ontology_candidates": ontology_candidates,
        }

    @app.get("/ontology")
    async def get_ontology_root() -> dict[str, Any]:
        cats = list_categories()
        return {
            "ontology_version": get_ontology_version(),
            "categories": cats,
        }

    @app.get("/ontology/{category:path}")
    async def get_ontology_category(category: str) -> dict[str, Any]:
        cat_def = get_category(category)
        if cat_def is None:
            raise HTTPException(status_code=404, detail=f"Category '{category}' not found")
        schema = schema_for_category(cat_def.id)
        schema["extends"] = cat_def.extends
        schema["keywords"] = list(cat_def.keywords)
        schema["discriminative_fields"] = list(cat_def.discriminative_fields)
        return schema

    @app.get("/mcp/status")
    async def mcp_status_endpoint() -> dict[str, Any]:
        entry = build_mcp_entry(
            server_name=DEFAULT_SERVER_NAME,
            searxng_url=cfg.searxng_url,
            db_url=cfg.db_url,
            offline=cfg.offline,
            fixtures=cfg.fixtures_path,
        )
        return {
            "targets": get_mcp_status(),
            "snippet": {"mcpServers": {DEFAULT_SERVER_NAME: entry}},
        }

    @app.post("/mcp/install")
    async def mcp_install_endpoint(request: Request) -> dict[str, Any]:
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON body: {_sanitize_error(exc)}") from exc
        if not isinstance(body, Mapping):
            raise HTTPException(status_code=422, detail="JSON body must be an object")

        target = str(body.get("target") or "").strip()
        if target not in MCP_TARGETS:
            supported = ", ".join(sorted(MCP_TARGETS))
            raise HTTPException(
                status_code=422,
                detail=f"Unknown MCP target '{target}'. Supported: {supported}",
            )

        action = str(body.get("action") or "").strip().lower()
        if action not in ("install", "uninstall"):
            raise HTTPException(
                status_code=422,
                detail="Invalid 'action'. Must be 'install' or 'uninstall'.",
            )

        try:
            if action == "install":
                res = install_mcp_target(
                    target,
                    server_name=DEFAULT_SERVER_NAME,
                    searxng_url=cfg.searxng_url,
                    db_url=cfg.db_url,
                    offline=cfg.offline,
                    fixtures=cfg.fixtures_path,
                )
            else:
                res = uninstall_mcp_target(
                    target,
                    server_name=DEFAULT_SERVER_NAME,
                )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=_sanitize_error(exc)) from exc

        return {
            "result": res,
            "targets": get_mcp_status(),
        }

    return app
