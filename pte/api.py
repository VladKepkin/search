"""FastAPI HTTP & SSE server for Product Truth Engine."""

import asyncio
import inspect
import json
import re
import time
import uuid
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
from .connectors import ConnectorRegistry, FixtureConnector, build_live_connectors
from .events import PipelineEvent
from .extract.llm import LLMExtractor
from .fetch import Fetcher
from .ontology import (
    get_category,
    get_ontology,
    get_ontology_version,
    list_categories,
    schema_for_category,
    suggest_ontology_additions,
)
from .pipeline import Budget, Pipeline
from .policy import DomainPolicy
from .query import detect_brand
from .serialize import to_document
from .storage import PTEStorage, create_storage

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
    return kw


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
        from fastapi.responses import JSONResponse, Response, StreamingResponse
    except ImportError as exc:
        raise RuntimeError("FastAPI is required: pip install 'pte[api]'") from exc

    cfg = config or ApiConfig()
    owns_storage = storage is None
    active_storage: PTEStorage = storage if storage is not None else create_storage(cfg.db_url, cache_dir=cfg.cache_dir)
    base_policy: DomainPolicy = policy if policy is not None else (
        DomainPolicy.from_file(cfg.policy_path) if cfg.policy_path else DomainPolicy.default()
    )
    active_ontology = ontology if ontology is not None else get_ontology()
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
            "rejected_pages": trace.get("rejected_pages", []),
            "copy_clusters": trace.get("copy_clusters", {}),
            "rounds_summary": trace.get("rounds_summary", []),
            "judge_decisions": trace.get("judge_decisions", []),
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
        domains = active_storage.list_ledger_entries(
            domain=domain,
            category=category,
            field=field,
            min_samples=min_samples,
            limit=limit,
        )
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

    return app
