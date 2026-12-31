"""Zero-dependency async JSON-RPC 2.0 MCP server for Product Truth Engine."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any, BinaryIO, Protocol

from .connectors import ConnectorRegistry, FixtureConnector, build_live_connectors
from .extract.llm import LLMExtractor
from .fetch import Fetcher, normalize_url
from .guard import prefilter_claims
from .mcp_sampling import MCPSamplingBackend
from .mcp_session import (
    FetcherConfig,
    Session,
    SessionStore,
    build_holes,
    compact_field,
    compact_identity,
    extract_relevant_excerpt,
    recompute_truth,
    submit_claims,
)
from .models import QueryVariant
from .ontology import CATEGORIES, category_path, get_ontology, specs_for
from .pipeline import Budget, Pipeline
from .policy import DomainPolicy
from .query import detect_brand, hole_queries
from .storage import create_storage
from .truth import Ledger

SUPPORTED_PROTOCOL_VERSIONS = ("2025-03-26", "2024-11-05")
SERVER_NAME = "product-truth-engine"
SERVER_VERSION = "0.1.0"


class MCPTransport(Protocol):
    async def read_message(self) -> dict[str, Any] | None: ...
    async def write_message(self, message: dict[str, Any]) -> None: ...
    async def close(self) -> None: ...


class StdioTransport:
    """Line-delimited JSON-RPC transport over raw binary stdio streams."""

    def __init__(self, raw_in: BinaryIO, raw_out: BinaryIO):
        self._in = raw_in
        self._out = raw_out
        self._write_lock = asyncio.Lock()

    async def read_message(self) -> dict[str, Any] | None:
        while True:
            line = await asyncio.to_thread(self._in.readline)
            if not line:
                return None
            text = line.decode("utf-8", errors="replace").strip()
            if not text:
                continue
            return json.loads(text)

    async def write_message(self, message: dict[str, Any]) -> None:
        payload = (json.dumps(message, ensure_ascii=False) + "\n").encode("utf-8")
        async with self._write_lock:
            def _write() -> None:
                self._out.write(payload)
                self._out.flush()
            await asyncio.to_thread(_write)

    async def close(self) -> None:
        return None


class MemoryTransport:
    """In-memory bidirectional transport for tests."""

    def __init__(self, inbox: asyncio.Queue[dict[str, Any] | str | None], outbox: asyncio.Queue[dict[str, Any] | str | None]):
        self._inbox = inbox
        self._outbox = outbox
        self._closed = False

    @classmethod
    def create_pair(cls) -> tuple[MemoryTransport, MemoryTransport]:
        q_a: asyncio.Queue[dict[str, Any] | str | None] = asyncio.Queue()
        q_b: asyncio.Queue[dict[str, Any] | str | None] = asyncio.Queue()
        return cls(q_a, q_b), cls(q_b, q_a)

    async def read_message(self) -> dict[str, Any] | None:
        item = await self._inbox.get()
        if item is None:
            return None
        if isinstance(item, str):
            return json.loads(item)
        return item

    async def write_message(self, message: dict[str, Any]) -> None:
        if self._closed:
            return
        await self._outbox.put(message)

    async def close(self) -> None:
        self._closed = True
        await self._outbox.put(None)


def _tool_definitions() -> list[dict[str, Any]]:
    return [
        {
            "name": "pte_resolve",
            "description": (
                "Resolve a product name into an evidenced, conflict-resolved specification document. "
                "Creates a session that can be refined with pte_submit_claims or pte_targeted_search."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Product name, optionally with brand, model, variant, or GTIN."},
                    "mode": {"type": "string", "enum": ["fast", "standard", "deep", "refresh"], "default": "standard"},
                    "category": {"type": "string", "description": "Optional ontology category hint."},
                    "schema": {"type": ["array", "object", "string"], "description": "Optional custom attribute schema (DSL string, JSON Schema object, or array of attribute specs)."},
                    "use_pkg": {"type": "boolean", "default": True, "description": "Check Product Knowledge Graph cache before live resolution."},
                    "offline": {"type": "boolean", "description": "Disable network and use cache/fixtures only."},
                    "fixtures": {"type": "string", "description": "Optional path to fixture index.json."},
                    "tier_a": {"type": "array", "items": {"type": "string"}, "description": "Domains to treat as Tier A."},
                    "tier_b": {"type": "array", "items": {"type": "string"}, "description": "Domains to treat as Tier B."},
                    "use_sampling": {"type": "boolean", "default": True, "description": "Use MCP sampling/createMessage if supported."},
                },
                "required": ["name"],
            },
        },
        {
            "name": "pte_search_and_fetch",
            "description": (
                "Search and fetch pages for a product session (or URLs directly) and return compact "
                "excerpts focused on unresolved specification holes for client-side extraction."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "session_id": {"type": "string", "description": "Existing session ID from pte_resolve."},
                    "query": {"type": "string", "description": "Optional search query to discover additional pages."},
                    "urls": {"type": "array", "items": {"type": "string"}, "description": "Optional explicit URLs to fetch."},
                    "max_pages": {"type": "integer", "minimum": 1, "maximum": 20, "default": 6},
                    "excerpt_chars": {"type": "integer", "minimum": 500, "maximum": 12000, "default": 3500},
                },
                "required": ["session_id"],
            },
        },
        {
            "name": "pte_submit_claims",
            "description": (
                "Submit verbatim, grounded product attribute claims into an active session. "
                "All claims are strictly verified against fetched page text, normalized, range-checked, and re-voted."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "session_id": {"type": "string"},
                    "claims": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "url": {"type": "string"},
                                "field": {"type": "string"},
                                "raw": {"type": "string"},
                                "evidence": {"type": "string"},
                                "context": {"type": ["string", "null"]},
                            },
                            "required": ["url", "field", "raw", "evidence"],
                        },
                    },
                },
                "required": ["session_id", "claims"],
            },
        },
        {
            "name": "pte_targeted_search",
            "description": (
                "Run a hole-driven targeted search round for specific missing or conflicting fields "
                "in an existing session, harvest new pages, and return updated truth state."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "session_id": {"type": "string"},
                    "fields": {"type": "array", "items": {"type": "string"}, "description": "Target field keys (e.g. weight_g)."},
                    "max_pages": {"type": "integer", "minimum": 1, "maximum": 20, "default": 8},
                },
                "required": ["session_id"],
            },
        },
        {
            "name": "pte_inspect_evidence",
            "description": (
                "Inspect all raw claims, sources, conflicts, and warnings for a field (or summary "
                "of all fields) inside an active session."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "session_id": {"type": "string"},
                    "field": {"type": "string", "description": "Optional field key (e.g. weight_g or core.weight_g)."},
                },
                "required": ["session_id"],
            },
        },
        {
            "name": "pte_list_ontology",
            "description": "List available product categories and their attribute specifications.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "category": {"type": "string", "description": "Optional category ID to inspect."},
                },
            },
        },
    ]


class _RPCError(Exception):
    def __init__(self, code: int, message: str, data: Any = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.data = data


class MCPServer:
    def __init__(
        self,
        transport: MCPTransport,
        *,
        default_config: dict[str, Any] | None = None,
        store: SessionStore | None = None,
    ):
        self.transport = transport
        self.default_config: dict[str, Any] = dict(default_config or {})
        max_sessions = int(self.default_config.get("max_sessions", 32))
        session_ttl = float(self.default_config.get("session_ttl", 1800.0))
        self.store = store if store is not None else SessionStore(max_sessions=max_sessions, ttl_seconds=session_ttl)
        self.client_supports_sampling = False
        self.protocol_version = SUPPORTED_PROTOCOL_VERSIONS[0]
        self._pending_requests: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._inflight_tasks: dict[Any, asyncio.Task[None]] = {}
        self._server_req_seq = 0
        self._tools = {t["name"]: t for t in _tool_definitions()}

    async def send_request(self, method: str, params: dict[str, Any], timeout: float = 45.0) -> dict[str, Any]:
        self._server_req_seq += 1
        req_id = f"pte-srv-{self._server_req_seq}"
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        self._pending_requests[req_id] = fut
        try:
            await self.transport.write_message(
                {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}
            )
            return await asyncio.wait_for(fut, timeout=timeout)
        finally:
            self._pending_requests.pop(req_id, None)

    async def run(self) -> None:
        try:
            await self._reader_loop()
        finally:
            for fut in self._pending_requests.values():
                if not fut.done():
                    fut.set_exception(RuntimeError("MCP server stopped"))
            self._pending_requests.clear()
            tasks = list(self._inflight_tasks.values())
            for task in tasks:
                if not task.done():
                    task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            await self.transport.close()

    async def _reader_loop(self) -> None:
        while True:
            try:
                msg = await self.transport.read_message()
            except json.JSONDecodeError:
                await self.transport.write_message(
                    {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {"code": -32700, "message": "Parse error"},
                    }
                )
                continue
            except Exception:
                await self.transport.write_message(
                    {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {"code": -32700, "message": "Parse error"},
                    }
                )
                continue

            if msg is None:
                break
            if not isinstance(msg, dict):
                await self.transport.write_message(
                    {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {"code": -32600, "message": "Invalid Request"},
                    }
                )
                continue

            # Response to server-initiated request (e.g. sampling/createMessage)
            if "id" in msg and "method" not in msg:
                fut = self._pending_requests.get(msg["id"])
                if fut is not None and not fut.done():
                    if "error" in msg and msg["error"] is not None:
                        err = msg["error"] if isinstance(msg["error"], dict) else {"code": -32000, "message": str(msg["error"])}
                        fut.set_exception(_RPCError(int(err.get("code", -32000)), str(err.get("message", "RPC error")), err.get("data")))
                    else:
                        fut.set_result(msg.get("result") or {})
                continue

            method = msg.get("method")
            req_id = msg.get("id")

            # Notification
            if method is not None and req_id is None:
                if method == "notifications/cancelled":
                    params = msg.get("params") or {}
                    cancel_id = params.get("requestId")
                    task = self._inflight_tasks.get(cancel_id)
                    if task is not None and not task.done():
                        task.cancel()
                # notifications/initialized and others are silently ignored
                continue

            # Request
            if method is not None and req_id is not None:
                task = asyncio.create_task(self._handle_request(msg))
                self._inflight_tasks[req_id] = task
                task.add_done_callback(lambda _t, rid=req_id: self._inflight_tasks.pop(rid, None))
                continue

            await self.transport.write_message(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32600, "message": "Invalid Request"},
                }
            )

    async def _handle_request(self, msg: dict[str, Any]) -> None:
        req_id = msg.get("id")
        method = msg.get("method")
        params = msg.get("params") if isinstance(msg.get("params"), dict) else {}
        try:
            result = await self._dispatch(str(method), params)
            await self.transport.write_message({"jsonrpc": "2.0", "id": req_id, "result": result})
        except asyncio.CancelledError:
            return
        except _RPCError as exc:
            err_obj: dict[str, Any] = {"code": exc.code, "message": exc.message}
            if exc.data is not None:
                err_obj["data"] = exc.data
            await self.transport.write_message({"jsonrpc": "2.0", "id": req_id, "error": err_obj})
        except Exception as exc:
            await self.transport.write_message(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32603, "message": f"Internal error: {exc}"},
                }
            )

    async def _dispatch(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        if method == "initialize":
            req_ver = params.get("protocolVersion")
            if req_ver in SUPPORTED_PROTOCOL_VERSIONS:
                self.protocol_version = req_ver
            else:
                self.protocol_version = SUPPORTED_PROTOCOL_VERSIONS[0]
            caps = params.get("capabilities") or {}
            self.client_supports_sampling = isinstance(caps.get("sampling"), dict)
            return {
                "protocolVersion": self.protocol_version,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
            }
        if method == "ping":
            return {}
        if method == "logging/setLevel":
            return {}
        if method == "tools/list":
            return {"tools": _tool_definitions()}
        if method == "tools/call":
            name = params.get("name")
            if not isinstance(name, str) or name not in self._tools:
                raise _RPCError(-32602, f"Unknown tool: {name!r}")
            arguments = params.get("arguments")
            if arguments is None:
                arguments = {}
            if not isinstance(arguments, dict):
                raise _RPCError(-32602, "Tool arguments must be an object")
            return await self._call_tool(name, arguments)
        raise _RPCError(-32601, f"Method not found: {method}")

    @staticmethod
    def _ok(payload: dict[str, Any]) -> dict[str, Any]:
        return {"content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}]}

    @staticmethod
    def _err(message: str) -> dict[str, Any]:
        return {"content": [{"type": "text", "text": message}], "isError": True}

    def _build_env(self, args: dict[str, Any]) -> tuple[ConnectorRegistry, FetcherConfig, DomainPolicy]:
        cfg = self.default_config
        cache_dir = Path(cfg.get("cache") or os.getenv("PTE_CACHE", ".pte_cache"))
        offline = bool(args["offline"]) if "offline" in args and args["offline"] is not None else bool(cfg.get("offline", False))
        fixtures_path = args.get("fixtures") if args.get("fixtures") is not None else cfg.get("fixtures")
        policy_path = cfg.get("policy") or os.getenv("PTE_DOMAIN_POLICY")
        policy = DomainPolicy.from_file(policy_path) if policy_path else DomainPolicy.default()

        connectors: list[Any] = []
        fallbacks: list[Any] = []
        local_map: dict[str, Path] = {}
        fx_tiers: dict[str, str] = {}
        if fixtures_path:
            fx = FixtureConnector(Path(fixtures_path))
            connectors.append(fx)
            local_map = fx.local_map()
            fx_tiers = fx.domain_tiers()

        tier_a = list(cfg.get("tier_a") or ()) + list(args.get("tier_a") or ())
        tier_b = list(cfg.get("tier_b") or ()) + list(args.get("tier_b") or ())
        mode = str(args.get("mode") or "standard")
        if not offline:
            name = str(args.get("name") or "")
            primary, fallbacks = build_live_connectors(
                mode=mode,
                brand=detect_brand(name) if name else None,
                tier_a=tier_a,
                searxng_url=cfg.get("searxng_url") or os.getenv("SEARXNG_URL"),
            )
            connectors.extend(primary)

        policy = policy.with_overrides(tiers=fx_tiers, tier_a=tier_a, tier_b=tier_b)
        if mode == "fast":
            registry = ConnectorRegistry(connectors, timeout=5.0, max_retries=0, fallback_connectors=fallbacks)
        else:
            registry = ConnectorRegistry(connectors, timeout=8.0, max_retries=1, fallback_connectors=fallbacks)
        fetcher_config = FetcherConfig(
            cache_dir=cache_dir,
            offline=offline,
            local_map=local_map,
            http_backend=str(cfg.get("http_backend", "httpx")),
            js_fallback=bool(cfg.get("js_fallback", False)),
            pdf_engine=str(cfg.get("pdf_engine", "pdfplumber")),
        )
        return registry, fetcher_config, policy

    async def _call_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        try:
            if name == "pte_resolve":
                return await self._tool_resolve(args)
            if name == "pte_search_and_fetch":
                return await self._tool_search_and_fetch(args)
            if name == "pte_submit_claims":
                return await self._tool_submit_claims(args)
            if name == "pte_targeted_search":
                return await self._tool_targeted_search(args)
            if name == "pte_inspect_evidence":
                return await self._tool_inspect_evidence(args)
            if name == "pte_list_ontology":
                return await self._tool_list_ontology(args)
        except KeyError as exc:
            return self._err(str(exc))
        except ValueError as exc:
            return self._err(str(exc))
        raise _RPCError(-32602, f"Unknown tool: {name!r}")

    async def _tool_resolve(self, args: dict[str, Any]) -> dict[str, Any]:
        name = str(args.get("name") or "").strip()
        if not name:
            return self._err("Missing required argument: name")
        mode = str(args.get("mode") or "standard")
        if mode not in ("fast", "standard", "deep", "refresh"):
            return self._err(f"Invalid mode: {mode!r}")
        category = args.get("category")
        if category is not None and category not in CATEGORIES:
            return self._err(f"Unknown category: {category!r}")
        use_sampling = bool(args.get("use_sampling", True))
        use_pkg = bool(args.get("use_pkg", True))
        custom_schema = args.get("schema")

        budget = {
            "fast": Budget(max_rounds=1, max_pages=20, max_seconds=8, max_llm_calls=2),
            "standard": Budget(max_llm_calls=8),
            "deep": Budget(max_rounds=8, max_pages=200, max_seconds=300, max_llm_calls=25),
            "refresh": Budget(max_rounds=1, max_pages=30, max_seconds=20, max_llm_calls=4),
        }[mode]
        registry, fetcher_config, policy = self._build_env(args)
        ledger = Ledger()

        llm: Any
        if use_sampling and self.client_supports_sampling:
            llm = MCPSamplingBackend(
                lambda params: self.send_request("sampling/createMessage", params),
            )
        else:
            llm = LLMExtractor(provider="none")

        db_target = self.default_config.get("db")
        storage = create_storage(db_target, cache_dir=fetcher_config.cache_dir) if db_target else None
        try:
            async with fetcher_config.create() as fetcher:
                pipeline = Pipeline(
                    registry,
                    fetcher,
                    ledger=ledger,
                    llm=llm,
                    budget=budget,
                    policy=policy,
                    storage=storage,
                )
                hints = {"category": category} if category else None
                out, state = await pipeline.run_with_state(
                    name,
                    hints=hints,
                    mode=mode,
                    use_pkg=use_pkg,
                    refresh=(mode == "refresh"),
                    schema=custom_schema,
                )
        finally:
            if storage is not None:
                storage.close()

        now = time.monotonic()
        session_id = "sess_" + uuid.uuid4().hex[:12]
        session = Session(
            session_id=session_id,
            created_at=now,
            last_accessed=now,
            hypothesis=state["hypothesis"],
            anchor=state["anchor"],
            specs=state["specs"],
            policy=policy,
            registry=registry,
            fetcher_config=fetcher_config,
            ledger=ledger,
            pages=state["pages"],
            page_matches=state["page_matches"],
            page_tiers=state["page_tiers"],
            page_kinds=state["page_kinds"],
            lead_hints=state["lead_hints"],
            structured_cache=state["structured_cache"],
            claims=state["claims"],
            fields=state["fields"],
            warnings=state["warnings"],
            unresolved=state["unresolved"],
            offers=state["offers"],
            images=state["images"],
            trace=state["trace"],
            rounds=state["rounds"],
            mode=state["mode"],
            llm_extracted_urls=state["llm_extracted_urls"],
        )
        for p in session.pages:
            session.index_page(p)
        self.store.put(session)

        compact_fields: dict[str, Any] = {}
        for k, spec in session.specs.items():
            rf = session.fields.get(k)
            if rf is not None and rf.status != "unknown":
                compact_fields[f"{spec.section}.{k}"] = compact_field(rf)

        holes = [f"{s.section}.{s.key}" for s in build_holes(session.fields, session.specs)]
        pages_summary = [
            {
                "url": p.url,
                "domain": p.domain,
                "tier": session.page_tiers.get(p.url) or session.policy.tier_for(p, session.lead_hints.get(normalize_url(p.url))),
                "entity_match": session.page_matches[p.url].score if p.url in session.page_matches else None,
                "mime": p.mime,
                "llm_extracted": p.url in session.llm_extracted_urls,
            }
            for p in session.pages
        ]

        return self._ok(
            {
                "session_id": session_id,
                "identity": compact_identity(out.identity, session.anchor.category),
                "fields": compact_fields,
                "holes": holes,
                "warnings": list(session.warnings),
                "pages": pages_summary,
                "meta": {
                    "mode": out.meta.mode,
                    "rounds": out.meta.rounds,
                    "pages_fetched": out.meta.pages_fetched,
                    "sources_consulted": out.meta.sources_consulted,
                    "duration_ms": out.meta.duration_ms,
                    "sampling_used": bool(use_sampling and self.client_supports_sampling),
                    "sampling_calls": llm.usage.calls,
                },
            }
        )

    async def _tool_search_and_fetch(self, args: dict[str, Any]) -> dict[str, Any]:
        session_id = str(args.get("session_id") or "").strip()
        if not session_id:
            return self._err("Missing required argument: session_id")
        session = self.store.get(session_id)
        query = args.get("query")
        explicit_urls = [str(u).strip() for u in (args.get("urls") or ()) if str(u).strip()]
        max_pages = max(1, min(20, int(args.get("max_pages", 6))))
        excerpt_chars = max(500, min(12000, int(args.get("excerpt_chars", 3500))))

        holes = build_holes(session.fields, session.specs)
        async with session.lock:
            target_urls: list[str] = list(explicit_urls)
            if query:
                qv = QueryVariant(text=str(query), purpose="harvest", lang="en")
                leads = await session.registry.search_all([qv])
                for l in leads:
                    session.lead_hints.setdefault(normalize_url(l.url), l.tier_hint)
                    if l.url not in target_urls:
                        target_urls.append(l.url)

            new_urls = [u for u in target_urls if session.find_page(u) is None][:max_pages]
            fetched_pages = []
            if new_urls:
                async with session.fetcher_config.create() as fetcher:
                    fetched_pages = await fetcher.fetch_many(new_urls)
                if fetched_pages:
                    pipeline = Pipeline(
                        session.registry,
                        session.fetcher_config.create(),
                        ledger=session.ledger,
                        llm=LLMExtractor(provider="none"),
                        policy=session.policy,
                    )
                    nc, no, ni = await pipeline.harvest(
                        session.anchor,
                        fetched_pages,
                        session.lead_hints,
                        session.trace,
                        needed_fields={s.key for s in holes},
                        structured_cache=session.structured_cache,
                        page_matches_out=session.page_matches,
                        page_tiers_out=session.page_tiers,
                        page_kinds_out=session.page_kinds,
                    )
                    nc = prefilter_claims(nc, session.specs, session.trace.events)
                    session.pages.extend(fetched_pages)
                    for p in fetched_pages:
                        session.index_page(p)
                    session.claims.extend(nc)
                    session.offers.extend(no)
                    session.images.extend(ni)
                    recompute_truth(session)

            # Collect pages to present excerpts for
            present_pages = list(fetched_pages)
            if not present_pages:
                for u in target_urls:
                    p = session.find_page(u)
                    if p is not None and p not in present_pages:
                        present_pages.append(p)
            if not present_pages:
                present_pages = sorted(
                    session.pages,
                    key=lambda p: -(session.page_matches[p.url].score if p.url in session.page_matches else 0.0),
                )[:max_pages]

            holes = build_holes(session.fields, session.specs)
            pages_out = []
            for p in present_pages[:max_pages]:
                excerpt, truncated = extract_relevant_excerpt(p.text, holes, max_chars=excerpt_chars)
                m = session.page_matches.get(p.url)
                pages_out.append(
                    {
                        "url": p.url,
                        "domain": p.domain,
                        "tier": session.page_tiers.get(p.url) or session.policy.tier_for(p, session.lead_hints.get(normalize_url(p.url))),
                        "entity_match": m.score if m else None,
                        "mime": p.mime,
                        "truncated": truncated,
                        "excerpt": excerpt,
                    }
                )

            return self._ok(
                {
                    "session_id": session.session_id,
                    "fetched_count": len(fetched_pages),
                    "pages": pages_out,
                    "holes": [f"{s.section}.{s.key}" for s in holes],
                }
            )

    async def _tool_submit_claims(self, args: dict[str, Any]) -> dict[str, Any]:
        session_id = str(args.get("session_id") or "").strip()
        if not session_id:
            return self._err("Missing required argument: session_id")
        claims_in = args.get("claims")
        if not isinstance(claims_in, list):
            return self._err("Argument 'claims' must be a list")
        session = self.store.get(session_id)
        result = await submit_claims(session, claims_in)
        return self._ok(result)

    async def _tool_targeted_search(self, args: dict[str, Any]) -> dict[str, Any]:
        session_id = str(args.get("session_id") or "").strip()
        if not session_id:
            return self._err("Missing required argument: session_id")
        session = self.store.get(session_id)
        requested_fields = args.get("fields") or []
        max_pages = max(1, min(20, int(args.get("max_pages", 8))))

        async with session.lock:
            target_specs = []
            if requested_fields:
                for raw_f in requested_fields:
                    fk = str(raw_f).split(".", 1)[1] if str(raw_f).startswith(("core.", "attributes.")) else str(raw_f)
                    if fk not in session.specs:
                        return self._err(f"Unknown field for category {session.anchor.category!r}: {raw_f!r}")
                    target_specs.append(session.specs[fk])
            else:
                target_specs = build_holes(session.fields, session.specs)[:6]

            queries: list[QueryVariant] = []
            for spec in target_specs:
                qs = hole_queries(
                    session.anchor.brand,
                    session.anchor.model or session.hypothesis.raw,
                    session.anchor.identifiers.mpn,
                    spec.key,
                    session.anchor.category,
                    session.anchor.langs,
                )[:2]
                for q in qs:
                    queries.append(q)
                    session.trace.search_log[spec.key].append(q.text)

            leads = await session.registry.search_all(queries) if queries else []
            for l in leads:
                session.lead_hints.setdefault(normalize_url(l.url), l.tier_hint)
            new_urls = [l.url for l in leads if session.find_page(l.url) is None][:max_pages]

            new_pages = []
            new_claims_count = 0
            if new_urls:
                async with session.fetcher_config.create() as fetcher:
                    new_pages = await fetcher.fetch_many(new_urls)
                if new_pages:
                    pipeline = Pipeline(
                        session.registry,
                        session.fetcher_config.create(),
                        ledger=session.ledger,
                        llm=LLMExtractor(provider="none"),
                        policy=session.policy,
                    )
                    nc, no, ni = await pipeline.harvest(
                        session.anchor,
                        new_pages,
                        session.lead_hints,
                        session.trace,
                        needed_fields={s.key for s in target_specs},
                        structured_cache=session.structured_cache,
                        page_matches_out=session.page_matches,
                        page_tiers_out=session.page_tiers,
                        page_kinds_out=session.page_kinds,
                    )
                    nc = prefilter_claims(nc, session.specs, session.trace.events)
                    new_claims_count = len(nc)
                    session.pages.extend(new_pages)
                    for p in new_pages:
                        session.index_page(p)
                    session.claims.extend(nc)
                    session.offers.extend(no)
                    session.images.extend(ni)
                    session.rounds += 1
                    recompute_truth(session)

            updated_fields: dict[str, Any] = {}
            for s in target_specs:
                rf = session.fields.get(s.key)
                if rf is not None and rf.status != "unknown":
                    updated_fields[f"{s.section}.{s.key}"] = compact_field(rf)

            return self._ok(
                {
                    "session_id": session.session_id,
                    "queries": [q.text for q in queries],
                    "pages_fetched": len(new_pages),
                    "new_claims": new_claims_count,
                    "updated_fields": updated_fields,
                    "remaining_holes": [f"{s.section}.{s.key}" for s in build_holes(session.fields, session.specs)],
                    "warnings": list(session.warnings),
                }
            )

    async def _tool_inspect_evidence(self, args: dict[str, Any]) -> dict[str, Any]:
        session_id = str(args.get("session_id") or "").strip()
        if not session_id:
            return self._err("Missing required argument: session_id")
        session = self.store.get(session_id)
        raw_field = args.get("field")

        if raw_field:
            fk = str(raw_field).split(".", 1)[1] if str(raw_field).startswith(("core.", "attributes.")) else str(raw_field)
            if fk not in session.specs:
                return self._err(f"Unknown field for category {session.anchor.category!r}: {raw_field!r}")
            spec = session.specs[fk]
            rf = session.fields.get(fk)
            field_claims = [
                {
                    "url": c.url,
                    "domain": c.domain,
                    "tier": c.tier,
                    "value": c.value,
                    "unit": c.unit,
                    "raw": c.raw,
                    "span": c.span,
                    "context": c.context,
                    "extractor": c.extractor,
                    "entity_match": c.entity_match,
                    "independence_cluster": c.independence_cluster,
                }
                for c in session.claims
                if c.field == fk
            ]
            return self._ok(
                {
                    "session_id": session.session_id,
                    "field": f"{spec.section}.{fk}",
                    "resolved": compact_field(rf) if rf is not None else {"value": None, "status": "unknown", "confidence": 0.0},
                    "claims": field_claims,
                    "warnings": list(session.warnings),
                }
            )

        summary_fields = {
            f"{spec.section}.{k}": compact_field(session.fields[k])
            for k, spec in session.specs.items()
            if k in session.fields and session.fields[k].status != "unknown"
        }
        return self._ok(
            {
                "session_id": session.session_id,
                "category": session.anchor.category,
                "total_claims": len(session.claims),
                "total_pages": len(session.pages),
                "fields": summary_fields,
                "holes": [f"{s.section}.{s.key}" for s in build_holes(session.fields, session.specs)],
                "warnings": list(session.warnings),
            }
        )

    async def _tool_list_ontology(self, args: dict[str, Any]) -> dict[str, Any]:
        ont = get_ontology()
        cat = args.get("category")
        if cat is not None:
            cat_def = ont.get_category(cat)
            if cat_def is None:
                return self._err(f"Unknown category: {cat!r}")
            return self._ok(
                {
                    "ontology_version": ont.version,
                    "category": cat_def.id,
                    "path": list(cat_def.path),
                    "fields": [
                        {
                            "key": s.key,
                            "section": s.section,
                            "kind": s.kind,
                            "unit": s.unit,
                            "synonyms": list(s.synonyms),
                            "variant_specific": s.variant_specific,
                            "weight": s.weight,
                            "range": list(s.range) if s.range is not None else None,
                        }
                        for s in ont.specs_for(cat_def.id)
                    ],
                }
            )
        return self._ok(
            {
                "ontology_version": ont.version,
                "categories": [
                    {
                        "id": cid,
                        "path": list(ont.categories[cid].path),
                        "keywords": list(ont.categories[cid].keywords),
                        "field_count": len(ont.specs_for(cid)),
                    }
                    for cid in ont.list_categories()
                ],
            }
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="pte-mcp")
    ap.add_argument("--cache", default=os.getenv("PTE_CACHE", ".pte_cache"))
    ap.add_argument("--db", default=os.getenv("PTE_DATABASE_URL"))
    ap.add_argument("--policy", default=os.getenv("PTE_DOMAIN_POLICY"))
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--fixtures", help="path to fixture index.json")
    ap.add_argument("--tier-a", nargs="*")
    ap.add_argument("--tier-b", nargs="*")
    ap.add_argument("--max-sessions", type=int, default=32)
    ap.add_argument("--session-ttl", type=float, default=1800.0)
    ap.add_argument("--searxng-url", default=os.getenv("SEARXNG_URL"))
    ap.add_argument("--http-backend", choices=["httpx", "curl_cffi", "auto"], default="httpx")
    ap.add_argument("--js-fallback", action="store_true")
    ap.add_argument("--pdf-engine", choices=["pdfplumber", "docling", "auto"], default="pdfplumber")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    raw_out = os.fdopen(os.dup(sys.stdout.fileno()), "wb", buffering=0)
    sys.stdout = sys.stderr
    args = parse_args(argv)
    default_config: dict[str, Any] = {
        "cache": args.cache,
        "db": args.db,
        "policy": args.policy,
        "offline": args.offline,
        "fixtures": args.fixtures,
        "tier_a": args.tier_a or [],
        "tier_b": args.tier_b or [],
        "max_sessions": args.max_sessions,
        "session_ttl": args.session_ttl,
        "searxng_url": args.searxng_url,
        "http_backend": args.http_backend,
        "js_fallback": args.js_fallback,
        "pdf_engine": args.pdf_engine,
    }
    transport = StdioTransport(sys.stdin.buffer, raw_out)
    server = MCPServer(transport, default_config=default_config)
    asyncio.run(server.run())
    return 0


if __name__ == "__main__":
    sys.exit(main())
