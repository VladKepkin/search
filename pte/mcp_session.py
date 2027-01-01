"""Session management, compact projections, and claim validation for the MCP server."""
from __future__ import annotations

import asyncio
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .connectors.base import ConnectorRegistry
from .extract.tables import detect_context
from .fetch import DEFAULT_CACHE_TTL, Fetcher, normalize_url
from .guard import cross_field, evidence_grounded, grounded, in_range
from .independence import assign_clusters
from .match import variant_field_allowed
from .models import Anchor, Claim, EntityMatch, Page, QueryHypothesis, ResolvedField, Tier, Unresolved
from .normalize import equivalent, normalize_value
from .ontology import AttrSpec
from .pipeline import Trace
from .policy import DomainPolicy
from .truth import Ledger, truth_discovery


@dataclass(frozen=True)
class FetcherConfig:
    cache_dir: Path
    offline: bool
    local_map: dict[str, Path] = field(default_factory=dict)
    per_domain: int = 3
    timeout: float = 15.0
    total_concurrency: int = 16
    cache_ttl: float | None = DEFAULT_CACHE_TTL
    http_backend: str = "httpx"
    js_fallback: bool = False
    pdf_engine: str = "pdfplumber"

    def create(self) -> Fetcher:
        return Fetcher(
            self.cache_dir,
            offline=self.offline,
            local_map=self.local_map,
            per_domain=self.per_domain,
            timeout=self.timeout,
            total_concurrency=self.total_concurrency,
            cache_ttl=self.cache_ttl,
            http_backend=self.http_backend,  # type: ignore[arg-type]
            js_fallback=self.js_fallback,
            pdf_engine=self.pdf_engine,  # type: ignore[arg-type]
        )


@dataclass
class Session:
    session_id: str
    created_at: float
    last_accessed: float
    hypothesis: QueryHypothesis
    anchor: Anchor
    specs: dict[str, AttrSpec]
    policy: DomainPolicy
    registry: ConnectorRegistry
    fetcher_config: FetcherConfig
    ledger: Ledger
    pages: list[Page] = field(default_factory=list)
    pages_by_url: dict[str, Page] = field(default_factory=dict)
    pages_by_final_url: dict[str, Page] = field(default_factory=dict)
    page_matches: dict[str, EntityMatch] = field(default_factory=dict)
    page_tiers: dict[str, Tier] = field(default_factory=dict)
    page_kinds: dict[str, str] = field(default_factory=dict)
    lead_hints: dict[str, str | None] = field(default_factory=dict)
    structured_cache: dict[str, dict[str, Any]] = field(default_factory=dict)
    claims: list[Claim] = field(default_factory=list)
    fields: dict[str, ResolvedField] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    unresolved: list[Unresolved] = field(default_factory=list)
    offers: list[dict[str, Any]] = field(default_factory=list)
    images: list[dict[str, Any]] = field(default_factory=list)
    trace: Trace = field(default_factory=Trace)
    rounds: int = 1
    mode: str = "standard"
    llm_extracted_urls: set[str] = field(default_factory=set)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    def index_page(self, page: Page) -> None:
        self.pages_by_url[normalize_url(page.url)] = page
        if page.final_url:
            self.pages_by_final_url[normalize_url(page.final_url)] = page

    def find_page(self, url: str) -> Page | None:
        nu = normalize_url(url)
        return self.pages_by_url.get(nu) or self.pages_by_final_url.get(nu)


class SessionStore:
    """In-memory LRU + TTL store for active MCP resolution sessions."""

    def __init__(self, max_sessions: int = 32, ttl_seconds: float = 1800.0):
        self.max_sessions = max_sessions
        self.ttl_seconds = float(ttl_seconds)
        self._sessions: OrderedDict[str, Session] = OrderedDict()

    def _evict_expired(self, now: float | None = None) -> None:
        ts = time.monotonic() if now is None else now
        expired = [sid for sid, s in self._sessions.items() if ts - s.last_accessed > self.ttl_seconds]
        for sid in expired:
            del self._sessions[sid]

    def get(self, session_id: str) -> Session:
        now = time.monotonic()
        self._evict_expired(now)
        sess = self._sessions.get(session_id)
        if sess is None:
            raise KeyError(f"Unknown or expired session: {session_id}")
        sess.last_accessed = now
        self._sessions.move_to_end(session_id)
        return sess

    def put(self, session: Session) -> None:
        now = time.monotonic()
        self._evict_expired(now)
        session.last_accessed = now
        if session.session_id in self._sessions:
            self._sessions.move_to_end(session.session_id)
        else:
            while len(self._sessions) >= self.max_sessions:
                self._sessions.popitem(last=False)
        self._sessions[session.session_id] = session

    def __len__(self) -> int:
        return len(self._sessions)


def compact_field(rf: ResolvedField) -> dict[str, Any]:
    """Compact MCP representation of a ResolvedField (caller filters out unknown)."""
    out: dict[str, Any] = {
        "value": rf.value,
        "status": rf.status,
        "confidence": rf.confidence,
    }
    if rf.unit is not None:
        out["unit"] = rf.unit
    if rf.resolution is not None:
        out["votes"] = rf.resolution.independent_votes
    if rf.sources:
        out["sources"] = [
            {
                "url": s.url,
                "tier": s.tier,
                "snippet": s.snippet[:200],
            }
            for s in rf.sources[:5]
        ]
    if rf.candidates:
        out["candidates"] = [
            {
                "value": c.value,
                "unit": c.unit,
                "score": c.score,
                "sources": c.sources[:3],
                **({"rejected_reason": c.rejected_reason} if c.rejected_reason else {}),
            }
            for c in rf.candidates[:4]
        ]
    if rf.context is not None:
        out["context"] = rf.context
    return out


def compact_identity(idn: dict[str, Any], category: str) -> dict[str, Any]:
    def _val(node: Any) -> Any:
        if isinstance(node, ResolvedField):
            return node.value
        if isinstance(node, dict) and "value" in node:
            return node["value"]
        return node

    variant_axes: dict[str, Any] = {}
    raw_var = idn.get("variant")
    if isinstance(raw_var, dict) and isinstance(raw_var.get("axes"), dict):
        for k, v in raw_var["axes"].items():
            val = _val(v)
            if val is not None:
                variant_axes[k] = val

    return {
        "status": idn.get("status"),
        "confidence": idn.get("confidence"),
        "canonical_name": idn.get("canonical_name"),
        "brand": _val(idn.get("brand")),
        "model": _val(idn.get("model")),
        "mpn": _val(idn.get("mpn")),
        "gtins": _val(idn.get("gtins")) or [],
        "category": category,
        "variant_axes": variant_axes,
    }


_GENERIC_NOISE_HOLES = frozenset({
    "color",
    "in_the_box",
    "country_of_origin",
    "length_mm",
    "width_mm",
    "height_mm",
})


def build_holes(
    fields: dict[str, ResolvedField],
    specs: dict[str, AttrSpec],
    category: str | None = None,
) -> list[AttrSpec]:
    skip_noise = category == "generic"
    ranked: list[tuple[float, AttrSpec]] = []
    for key, spec in specs.items():
        if skip_noise and key in _GENERIC_NOISE_HOLES:
            continue
        rf = fields.get(key)
        if rf is None or rf.status in ("unknown", "single_source", "conflict"):
            ranked.append((spec.weight * (1.0 - (rf.confidence if rf else 0.0)), spec))
    return [s for _, s in sorted(ranked, key=lambda t: -t[0])]


def _spec_terms(spec: AttrSpec) -> list[str]:
    terms = [spec.key.replace("_", " ")]
    terms.extend(spec.synonyms)
    terms.extend(spec.human.values())
    return [t.lower() for t in terms if t]


def extract_relevant_excerpt(text: str, holes: list[AttrSpec], max_chars: int = 3500) -> tuple[str, bool]:
    """Return a compact excerpt centered on lines matching hole synonyms, falling back to prefix."""
    if not text:
        return "", False
    if len(text) <= max_chars:
        return text, False

    lines = text.splitlines()
    terms: list[str] = []
    for s in holes:
        terms.extend(_spec_terms(s))
    if not terms:
        return text[:max_chars], True

    hit_indices: set[int] = set()
    for i, line in enumerate(lines):
        low = line.lower()
        if any(t in low for t in terms):
            for j in range(max(0, i - 2), min(len(lines), i + 3)):
                hit_indices.add(j)

    if not hit_indices:
        return text[:max_chars], True

    parts: list[str] = []
    head = text[:500].strip()
    if head:
        parts.append(head)
    total = len(head)

    ordered = sorted(hit_indices)
    chunk_lines: list[str] = []
    prev = -2
    for idx in ordered:
        line = lines[idx]
        if prev >= 0 and idx > prev + 1 and chunk_lines:
            chunk = "\n".join(chunk_lines)
            if total + len(chunk) + 5 > max_chars:
                break
            parts.append(chunk)
            total += len(chunk) + 5
            chunk_lines = []
        chunk_lines.append(line)
        prev = idx
    if chunk_lines and total < max_chars:
        chunk = "\n".join(chunk_lines)
        remaining = max_chars - total - (5 if parts else 0)
        if remaining > 0:
            parts.append(chunk[:remaining])

    excerpt = "\n...\n".join(parts)
    if len(excerpt) > max_chars:
        excerpt = excerpt[:max_chars]
    return excerpt, True


def _conflict_reason(rf: ResolvedField) -> str:
    parts = []
    for c in rf.candidates[:3]:
        parts.append(
            f"{c.value}{' ' + c.unit if c.unit else ''} ({c.score:.2f}; {len(c.sources)} page(s)"
            f"{'; ' + c.rejected_reason if c.rejected_reason else ''})"
        )
    return "candidates: " + " vs ".join(parts)


def recompute_truth(session: Session) -> None:
    clusters = assign_clusters(session.claims, page_texts={p.url: p.text for p in session.pages}, policy=session.policy)
    for c in session.claims:
        c.independence_cluster = clusters.get(c.url)
    session.fields = truth_discovery(session.claims, session.specs, session.ledger, session.anchor.category)
    session.warnings = cross_field(session.fields, session.trace.events, claims=session.claims)
    unresolved: list[Unresolved] = []
    for key, spec in session.specs.items():
        rf = session.fields.get(key)
        if rf is None or rf.status == "unknown":
            unresolved.append(
                Unresolved(
                    field=f"{spec.section}.{key}",
                    status="unknown",
                    reason=f"no claims after {session.rounds} round(s)",
                    candidates=[],
                    search_log=session.trace.search_log.get(key, []),
                )
            )
        elif rf.status == "conflict":
            unresolved.append(
                Unresolved(
                    field=f"{spec.section}.{key}",
                    status="conflict",
                    reason=_conflict_reason(rf),
                    candidates=rf.candidates,
                    search_log=session.trace.search_log.get(key, []),
                )
            )
    session.unresolved = unresolved


async def submit_claims(session: Session, claims_in: list[dict[str, Any]]) -> dict[str, Any]:
    async with session.lock:
        accepted: list[dict[str, Any]] = []
        rejected: list[dict[str, Any]] = []
        touched_fields: set[str] = set()

        for c_in in claims_in:
            if not isinstance(c_in, dict):
                rejected.append({"claim": c_in, "reason": "invalid_claim_object"})
                continue
            url = str(c_in.get("url") or "").strip()
            raw_field = str(c_in.get("field") or "").strip()
            raw = str(c_in.get("raw") or "").strip()
            evidence = str(c_in.get("evidence") or "").strip()

            page = session.find_page(url) if url else None
            if page is None:
                rejected.append({"url": url, "field": raw_field, "raw": raw, "reason": "url_not_in_session"})
                continue

            np_url = normalize_url(page.url)
            m = session.page_matches.get(np_url) or session.page_matches.get(page.url)
            if m is None or m.score < 0.5:
                rejected.append({"url": url, "field": raw_field, "raw": raw, "reason": "page_entity_match_too_low"})
                continue
            if any(v == "conflict_head" for v in m.axes_verdict.values()):
                rejected.append({"url": url, "field": raw_field, "raw": raw, "reason": "variant_head_conflict"})
                continue

            field_key = raw_field.split(".", 1)[1] if raw_field.startswith(("core.", "attributes.")) else raw_field
            spec = session.specs.get(field_key)
            if spec is None:
                rejected.append({"url": url, "field": raw_field, "raw": raw, "reason": "unknown_field"})
                continue

            if not evidence or not evidence_grounded(evidence, page.text):
                rejected.append({"url": url, "field": spec.key, "raw": raw, "reason": "evidence_not_grounded_in_page"})
                continue
            if not raw or not grounded(raw, evidence):
                rejected.append({"url": url, "field": spec.key, "raw": raw, "reason": "raw_not_grounded_in_evidence"})
                continue

            nv = normalize_value(raw, spec)
            if nv is None:
                rejected.append({"url": url, "field": spec.key, "raw": raw, "reason": "unparseable_value"})
                continue
            value, unit = nv
            if not in_range(spec, value):
                rejected.append({"url": url, "field": spec.key, "raw": raw, "reason": "out_of_range"})
                continue

            explicit_ctx = c_in.get("context")
            ctx = explicit_ctx if explicit_ctx is not None else detect_context(f"{spec.key} {raw}")
            if ctx == "package" and spec.key in ("length_mm", "width_mm", "height_mm"):
                rejected.append({"url": url, "field": spec.key, "raw": raw, "reason": "package_dimension_ignored"})
                continue
            if spec.variant_specific and not variant_field_allowed(spec.key, m, session.anchor):
                rejected.append({"url": url, "field": spec.key, "raw": raw, "reason": "variant_field_not_allowed"})
                continue

            is_dup = any(
                normalize_url(c.url) == np_url
                and c.field == spec.key
                and c.context == ctx
                and equivalent(c.value, value, spec)
                for c in session.claims
            )
            if is_dup:
                rejected.append({"url": url, "field": spec.key, "raw": raw, "reason": "duplicate_claim"})
                continue

            tier: Tier = (
                session.page_tiers.get(np_url)
                or session.page_tiers.get(page.url)
                or session.policy.tier_for(page, session.lead_hints.get(np_url))
            )
            kind = session.page_kinds.get(np_url) or session.page_kinds.get(page.url) or "product"
            spec_w = 1.0 if kind in ("product", "document") else 0.6

            session.claims.append(
                Claim(
                    field=spec.key,
                    value=value,
                    unit=unit,
                    raw=raw,
                    span=evidence,
                    context=ctx,
                    url=page.url,
                    domain=page.domain,
                    tier=tier,
                    extractor="mcp_client",
                    extractor_confidence=0.75,
                    entity_match=m.score,
                    variant_ok=m.variant_ok,
                    snapshot=page.snapshot,
                    fetched_at=page.fetched_at,
                    page_specificity=spec_w,
                )
            )
            accepted.append({"url": page.url, "field": f"{spec.section}.{spec.key}", "value": value, "unit": unit, "context": ctx})
            touched_fields.add(spec.key)

        if accepted:
            recompute_truth(session)

        updated_fields: dict[str, Any] = {}
        for k in sorted(touched_fields):
            rf = session.fields.get(k)
            if rf is not None and rf.status != "unknown":
                updated_fields[f"{session.specs[k].section}.{k}"] = compact_field(rf)

        remaining_holes = [
            f"{s.section}.{s.key}"
            for s in build_holes(session.fields, session.specs, category=session.anchor.category)
        ]
        return {
            "session_id": session.session_id,
            "accepted": accepted,
            "rejected": rejected,
            "updated_fields": updated_fields,
            "warnings": list(session.warnings),
            "remaining_holes": remaining_holes,
        }
