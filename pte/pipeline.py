"""Orchestrator: R0 understand -> R1 anchor -> R2 harvest -> R3 hole-driven rounds -> R4 truth -> R5 guard -> R6 assemble/learn."""
from __future__ import annotations

import asyncio
import json
import re
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Literal

from .calibration import apply_calibration_to_field
from .connectors import WaybackConnector, target_wayback_domains
from .connectors.base import ConnectorRegistry
from .events import EventSink, RunTraceBuilder
from .extract.barcode_image import barcode_image_available, recover_gtins_from_images
from .extract.llm import LLMExtractor
from .extract.structured import extract_structured, extract_structured_json, page_kind
from .extract.tables import CONTEXT_HINTS, detect_context, expand_kv_pair, extract_kv
from .fetch import Fetcher, normalize_url
from .fingerprint import apply_negative_evidence, build_negative_evidence
from .gtin import find_gtins
from .guard import check_identity, cross_field, evidence_grounded, grounded, prefilter_claims
from .independence import assign_clusters
from .judge import ConflictJudge
from .serialize import to_document
from .match import (
    canonicalize_variant,
    entity_match,
    evaluate_variant_axes,
    model_presence,
    variant_field_allowed,
)
from .models import (
    TIER_PRIOR,
    Anchor,
    Claim,
    EntityMatch,
    Identifiers,
    Lead,
    Output,
    Page,
    QueryHypothesis,
    QueryVariant,
    Resolution,
    ResolvedField,
    RunMeta,
    SourceRef,
    Tier,
    Unresolved,
    now_iso,
)
from .normalize import normalize_value
from .ontology import (
    BRAND_LEXICON,
    AttrSpec,
    category_path,
    infer_extra_spec,
    is_valid_extra_candidate,
    map_key,
    normalize_extra_key,
    parse_custom_schema,
    spec_index,
    synonym_index,
)
from .open_attrs import (
    OpenAttrCluster,
    OpenObservation,
    canonicalize_open_key,
    cluster_open_attributes,
    extract_unit_from_key,
    parse_open_value,
)
from .policy import DomainPolicy
from .query import generic_discovery_queries, hole_queries, normalize_model, understand
from .storage.base import ProductRecord, PTEStorage, RunRecord, make_canonical_alias, normalize_query_alias
from .truth import (
    Ledger,
    active_canonical_context,
    is_secondary_context_claim,
    resolve_field,
    truth_discovery,
)

__all__ = [
    "Budget",
    "CONTEXT_HINTS",
    "Pipeline",
    "PipelineConfig",
    "TIER_BY_DOMAIN",
    "Trace",
    "context_of",
    "map_key",
    "resolve",
    "tier_for",
]

TIER_BY_DOMAIN: dict[str, str] = {}  # deprecated read-only fallback; use DomainPolicy instead


@dataclass
class Budget:
    max_rounds: int = 3
    max_pages: int = 60
    max_seconds: float = 60.0
    gain_eps: float = 0.05
    max_llm_calls: int = 8
    llm_min_match: float = 0.7
    llm_sparse_threshold: int = 4
    max_judge_calls: int = 5


@dataclass
class PipelineConfig:
    mode: str = "standard"
    budget: Budget | None = None
    use_pkg: bool = True
    pkg_ttl_seconds: float = 7 * 86400.0
    refresh: bool = False
    collect_extra: bool = True
    open_attributes: bool = True
    open_attributes_mode: Literal["auto", "attributes", "extra"] = "auto"
    custom_schema: Any = None
    enable_judge: bool = False
    on_event: Any = None
    calibrator: Any = None


@dataclass
class Trace:
    events: list[str] = field(default_factory=list)
    search_log: dict[str, list[str]] = field(default_factory=lambda: defaultdict(list))

    def log(self, msg: str):
        self.events.append(msg)


def tier_for(page: Page, lead_hint: str | None, policy: DomainPolicy | None = None) -> str:
    if policy is not None:
        return policy.tier_for(page, lead_hint)
    base = DomainPolicy.default()
    if TIER_BY_DOMAIN:
        base = base.with_overrides(tiers=TIER_BY_DOMAIN)
    return base.tier_for(page, lead_hint)


def context_of(key: str, raw: str) -> str | None:
    return detect_context(f"{key} {raw}")


def _lookup_ids(ids: Identifiers, brand: str | None, model: str | None = None) -> Identifiers:
    other = dict(ids.other)
    if brand and "brand" not in other:
        other["brand"] = brand
    if model and "product_code" not in other:
        other["product_code"] = model
    return ids.model_copy(update={"other": other})


def _parse_iso_ts(ts: str | None) -> float | None:
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except ValueError:
        return None


def _canonical_req_axes(variant_tokens: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for tok in variant_tokens:
        if "=" not in tok:
            continue
        k, v = tok.split("=", 1)
        nk = k.strip().lower()
        nv = v.strip()
        if not nk or not nv:
            continue
        canon = canonicalize_variant(nk, nv)
        out[nk] = canon if canon is not None else nv.lower()
    return out


def _has_all_custom_fields(out: Output, custom_specs: list[AttrSpec]) -> bool:
    if not custom_specs:
        return True
    present = set(out.core.keys()) | set(out.attributes.keys()) | set(out.extra.keys())
    return all(s.key in present for s in custom_specs)


def _count_statuses(out: Output) -> tuple[int, int, int]:
    verified = conflict = unknown = 0
    for rf in (*out.core.values(), *out.attributes.values()):
        if rf.status == "verified":
            verified += 1
        elif rf.status == "conflict":
            conflict += 1
        elif rf.status == "unknown":
            unknown += 1
    return verified, conflict, unknown


def _make_run_record(
    out: Output,
    query: str,
    product_id: str | None,
    trace_dict: dict[str, Any],
) -> RunRecord:
    verified, conflict, unknown = _count_statuses(out)
    return RunRecord(
        run_id=out.meta.run_id,
        product_id=product_id,
        query=query,
        mode=out.meta.mode,
        duration_ms=out.meta.duration_ms,
        cost_usd=out.meta.cost_usd,
        verified_count=verified,
        conflict_count=conflict,
        unknown_count=unknown,
        doc_json=json.dumps(to_document(out), ensure_ascii=False),
        trace_json=json.dumps(trace_dict, ensure_ascii=False, default=str),
        created_at=out.meta.generated_at,
    )


def _build_aliases(
    out: Output,
    h: QueryHypothesis,
    canonical_key: str | None,
) -> list[tuple[str, str]]:
    aliases: list[tuple[str, str]] = []
    ident = out.identity
    gtins_rf = ident.get("gtins")
    gtins_val = gtins_rf.get("value") if isinstance(gtins_rf, dict) else getattr(gtins_rf, "value", None)
    for g in (gtins_val or ()) if isinstance(gtins_val, (list, tuple)) else ():
        if g:
            aliases.append((str(g).strip(), "gtin"))
    for g in h.identifiers.gtins:
        if g:
            aliases.append((str(g).strip(), "gtin"))
    mpn_rf = ident.get("mpn")
    mpn_val = mpn_rf.get("value") if isinstance(mpn_rf, dict) else getattr(mpn_rf, "value", None)
    if isinstance(mpn_val, str) and mpn_val.strip():
        aliases.append((mpn_val.strip().lower(), "mpn"))
    if canonical_key:
        aliases.append((canonical_key, "canonical"))
    qnorm = normalize_query_alias(h.raw)
    if qnorm:
        aliases.append((qnorm, "query"))
    seen: set[tuple[str, str]] = set()
    uniq: list[tuple[str, str]] = []
    for k, t in aliases:
        if (k, t) not in seen:
            seen.add((k, t))
            uniq.append((k, t))
    return uniq


def _anchor_from_identity(ident: dict[str, Any], h: QueryHypothesis) -> Anchor:
    def _field_val(obj: Any) -> Any:
        if isinstance(obj, dict):
            return obj.get("value")
        return getattr(obj, "value", None)

    def _field_urls(obj: Any) -> list[str]:
        srcs = obj.get("sources") if isinstance(obj, dict) else getattr(obj, "sources", None)
        if not srcs:
            return []
        urls: list[str] = []
        for s in srcs:
            u = s.get("url") if isinstance(s, dict) else getattr(s, "url", None)
            if u and u not in urls:
                urls.append(str(u))
        return urls

    brand = _field_val(ident.get("brand")) or h.brand
    model = _field_val(ident.get("model")) or h.model
    model_norm = ident.get("model_normalized") or h.model_normalized
    gtins_raw = _field_val(ident.get("gtins"))
    gtins = [str(g) for g in gtins_raw] if isinstance(gtins_raw, (list, tuple)) else list(h.identifiers.gtins)
    mpn_raw = _field_val(ident.get("mpn"))
    mpn = str(mpn_raw) if isinstance(mpn_raw, str) and mpn_raw.strip() else h.identifiers.mpn
    axes: dict[str, str] = {}
    var_obj = ident.get("variant")
    raw_axes = var_obj.get("axes") if isinstance(var_obj, dict) else None
    if isinstance(raw_axes, dict):
        for ak, av in raw_axes.items():
            val = _field_val(av)
            if val is not None:
                axes[str(ak)] = str(val)
    if not axes:
        axes = _canonical_req_axes(h.variant_tokens)
    supporting_urls: list[str] = []
    for k in ("brand", "model", "mpn", "gtins"):
        for u in _field_urls(ident.get(k)):
            if u not in supporting_urls:
                supporting_urls.append(u)
    cat_path = ident.get("category_path")
    if isinstance(cat_path, list) and cat_path:
        cat = "/".join(str(p) for p in cat_path) if cat_path != ["generic"] else "generic"
    else:
        cat = h.category
    return Anchor(
        brand=str(brand) if brand else None,
        model=str(model) if model else None,
        model_normalized=str(model_norm) if model_norm else None,
        identifiers=Identifiers(gtins=gtins, mpn=mpn),
        category=cat,
        variant_axes=axes,
        canonical_name=str(ident.get("canonical_name") or " ".join(x for x in [brand, model] if x)),
        confidence=float(ident.get("confidence") or 0.7),
        supporting_urls=supporting_urls,
        langs=["en"] + [l for l in ("de", "uk") if any(v.lang == l for v in h.variants)],
    )


def _reject_reason_from_match(m: EntityMatch) -> str:
    low_reason = (m.reason or "").lower()
    if "only sibling model present" in low_reason:
        return "sibling"
    if any(v in ("conflict_head", "conflict_body") for v in m.axes_verdict.values()):
        return "variant_mismatch"
    return "low_match"


_GENERIC_NOISY_CORE_HOLES: frozenset[str] = frozenset({
    "color",
    "in_the_box",
    "country_of_origin",
    "length_mm",
    "width_mm",
    "height_mm",
})


def _norm_match_key(k: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", k.lower())).strip()


def _build_open_observation(
    raw_key: str,
    raw_val: str,
    *,
    url: str,
    domain: str,
    tier: str,
    extractor: str,
    span: str,
) -> OpenObservation | None:
    norm_key = normalize_extra_key(raw_key)
    if not norm_key:
        return None
    hint_unit = extract_unit_from_key(raw_key)
    parsed = parse_open_value(raw_val, key_unit_hint=hint_unit)
    if parsed is None:
        return None
    val, unit, dim, kind = parsed
    canon_key, is_universal = canonicalize_open_key(raw_key, norm_key=norm_key)
    if not canon_key:
        return None
    return OpenObservation(
        raw_key=raw_key.strip(),
        norm_key=norm_key,
        canon_key=canon_key,
        raw_value=raw_val.strip(),
        value=val,
        unit=unit,
        dimension=dim,
        kind=kind,
        url=url,
        domain=domain,
        tier=tier,
        extractor=extractor,
        span=span,
        is_universal=is_universal,
    )


_ALL_BRAND_DOMAINS: frozenset[str] = frozenset(
    d.strip().lower().removeprefix("www.")
    for info in BRAND_LEXICON.values()
    for d in info.get("domains", ())
)


class Pipeline:
    def __init__(
        self,
        registry: ConnectorRegistry,
        fetcher: Fetcher,
        ledger: Ledger | None = None,
        llm: LLMExtractor | None = None,
        budget: Budget | None = None,
        on_event: Callable[..., Any] | None = None,
        policy: DomainPolicy | None = None,
        *,
        judge: ConflictJudge | None = None,
        enable_judge: bool = False,
        storage: PTEStorage | None = None,
        config: PipelineConfig | None = None,
        ontology: Any = None,
    ):
        self.registry, self.fetcher = registry, fetcher
        self.ledger = ledger or Ledger()
        self.llm = llm or LLMExtractor()
        self.storage = storage
        self.ontology = ontology
        self.config = config or PipelineConfig()
        self.budget = budget or self.config.budget or Budget()
        eff_on_event = on_event if on_event is not None else self.config.on_event
        self.on_event = eff_on_event or (lambda kind, data: None)
        if policy is not None:
            self.policy = policy
        elif TIER_BY_DOMAIN:
            self.policy = DomainPolicy.default().with_overrides(tiers=TIER_BY_DOMAIN)
        else:
            self.policy = DomainPolicy.default()
        self.enable_judge = enable_judge or self.config.enable_judge or (judge is not None)
        self.judge = judge if judge is not None else (ConflictJudge(self.llm) if self.enable_judge else None)

    def _structured_for(self, page: Page, cache: dict[str, dict[str, Any]] | None) -> dict[str, Any]:
        if page.raw_json is not None:
            if cache is not None and page.snapshot in cache:
                return cache[page.snapshot]
            st = extract_structured_json(page.raw_json)
            if cache is not None:
                cache[page.snapshot] = st
            return st
        if page.html is None:
            return extract_structured(None)
        if cache is not None and page.snapshot in cache:
            return cache[page.snapshot]
        st = extract_structured(page.html)
        if cache is not None:
            cache[page.snapshot] = st
        return st

    async def _emit_queries(
        self,
        sink: EventSink,
        trace_builder: RunTraceBuilder,
        queries: list[QueryVariant],
        *,
        round_num: int,
        stage: str,
        template_stats: dict[tuple[str, str], list[int]] | None = None,
        category: str = "generic",
    ) -> None:
        for q in queries:
            trace_builder.record_query(
                q.text,
                purpose=q.purpose,
                lang=q.lang,
                template_id=q.template_id,
                target_field=q.target_field,
                round_num=round_num,
            )
            if template_stats is not None and q.template_id:
                template_stats.setdefault((q.template_id, category), [0, 0])[1] += 1
            await sink.emit(
                "query_dispatched",
                {
                    "query": q.text,
                    "purpose": q.purpose,
                    "lang": q.lang,
                    "template_id": q.template_id,
                    "target_field": q.target_field,
                    "round": round_num,
                },
                stage=stage,
            )

    async def _fetch_pages(
        self,
        urls: list[str],
        sink: EventSink,
        trace_builder: RunTraceBuilder,
        *,
        stage: str,
        bypass_cache: bool = False,
        lead_hints: dict[str, str | None] | None = None,
    ) -> list[Page]:
        if not urls:
            return []
        pending_rejected: list[tuple[str, str, str, int]] = []

        def _on_rejected(url: str, reason: str, detail: str, status_code: int) -> None:
            pending_rejected.append((url, reason, detail, status_code))

        pages = await self.fetcher.fetch_many(urls, bypass_cache=bypass_cache, on_rejected=_on_rejected)
        for url, reason, detail, status_code in pending_rejected:
            trace_builder.record_rejected(url, reason, detail, status_code=status_code)
            await sink.emit(
                "page_rejected",
                {"url": url, "reason": reason, "detail": detail, "status_code": status_code},
                stage=stage,
            )
        for p in pages:
            hint = lead_hints.get(normalize_url(p.url)) if lead_hints else None
            tier = self.policy.tier_for(p, hint)
            trace_builder.record_fetched(
                p.url,
                domain=p.domain,
                tier=tier,
                status=p.status,
                mime=p.mime,
                from_cache=p.from_cache,
            )
            await sink.emit(
                "page_fetched",
                {
                    "url": p.url,
                    "domain": p.domain,
                    "tier": tier,
                    "status": p.status,
                    "mime": p.mime,
                    "from_cache": p.from_cache,
                },
                stage=stage,
            )
        return pages

    async def _bounded_search(
        self,
        queries: list[QueryVariant],
        t0: float,
        trace: Trace,
        *,
        label: str = "search",
        warnings_out: list[str] | None = None,
    ) -> list[Lead]:
        if not queries:
            return []
        remaining = max(1.5, self.budget.max_seconds - (time.monotonic() - t0))
        try:
            return await asyncio.wait_for(self.registry.search_all(queries), timeout=remaining)
        except asyncio.TimeoutError:
            msg = f"{label} timed out after {remaining:.1f}s budget"
            trace.log(msg)
            if warnings_out is not None:
                warnings_out.append(msg)
            return []

    async def _bounded_lookup(
        self,
        ids: Identifiers,
        t0: float,
        trace: Trace,
        *,
        label: str = "lookup",
        warnings_out: list[str] | None = None,
    ) -> list[Lead]:
        if not ids.any():
            return []
        remaining = max(1.5, self.budget.max_seconds - (time.monotonic() - t0))
        try:
            return await asyncio.wait_for(self.registry.lookup_all(ids), timeout=remaining)
        except asyncio.TimeoutError:
            msg = f"{label} timed out after {remaining:.1f}s budget"
            trace.log(msg)
            if warnings_out is not None:
                warnings_out.append(msg)
            return []

    # ---------- R1 ----------
    async def anchor(
        self,
        h: QueryHypothesis,
        trace: Trace,
        *,
        structured_cache: dict[str, dict[str, Any]] | None = None,
        sink: EventSink | None = None,
        trace_builder: RunTraceBuilder | None = None,
        t0: float | None = None,
        warnings_out: list[str] | None = None,
    ) -> tuple[Anchor, list[Page]]:
        eff_t0 = time.monotonic() if t0 is None else t0
        queries = [v for v in h.variants if v.purpose == "anchor"][:6]
        lookup_ids = _lookup_ids(h.identifiers, h.brand, h.model)
        if sink is not None and trace_builder is not None:
            await self._emit_queries(sink, trace_builder, queries, round_num=0, stage="anchor", category=h.category)
        anchor_search = await self._bounded_search(
            queries, eff_t0, trace, label="anchor search", warnings_out=warnings_out
        )
        anchor_lookup = await self._bounded_lookup(
            lookup_ids, eff_t0, trace, label="anchor lookup", warnings_out=warnings_out
        )
        leads = anchor_search + anchor_lookup
        for q in queries:
            trace.search_log["_anchor"].append(q.text)
        anchor_urls = [l.url for l in leads][: self.budget.max_pages // 2]
        if sink is not None and trace_builder is not None:
            lead_hints_local = {normalize_url(l.url): l.tier_hint for l in leads}
            pages = await self._fetch_pages(
                anchor_urls, sink, trace_builder, stage="anchor", lead_hints=lead_hints_local
            )
        else:
            pages = await self.fetcher.fetch_many(anchor_urls)
        if (
            not self.fetcher.offline
            and self.budget.max_rounds > 1
            and len(pages) < 2
            and "wayback" not in {c.id for c in self.registry.connectors}
        ):
            explicit_tier_a = [
                d for d, t in self.policy.tiers.items()
                if t == "A" and d.strip().lower().removeprefix("www.") not in _ALL_BRAND_DOMAINS
            ]
            wb_domains = target_wayback_domains(h.brand, explicit_tier_a)
            if wb_domains:
                wb = WaybackConnector(wb_domains)
                self.registry.register(wb)
                wb_leads = await self._bounded_search(
                    queries[:3], eff_t0, trace, label="wayback search", warnings_out=warnings_out
                )
                seen_urls = {p.url for p in pages}
                wb_urls = [l.url for l in wb_leads if normalize_url(l.url) not in seen_urls]
                if wb_urls:
                    leads = leads + wb_leads
                    wb_slice = wb_urls[: max(1, self.budget.max_pages // 4)]
                    if sink is not None and trace_builder is not None:
                        pages = pages + await self._fetch_pages(wb_slice, sink, trace_builder, stage="anchor")
                    else:
                        pages = pages + await self.fetcher.fetch_many(wb_slice)
        hints = {normalize_url(l.url): l.tier_hint for l in leads}
        axes = _canonical_req_axes(h.variant_tokens)
        tn = h.model_normalized or ""
        cands = []
        for p in pages:
            st = self._structured_for(p, structured_cache)
            ids = Identifiers(gtins=st["identity"].get("gtins") or find_gtins(p.text[:4000]), mpn=st["identity"].get("mpn"))
            title = st["identity"].get("name") or ""
            head = (title + " " + p.text[:400]).upper()
            n_exact, sibs = model_presence(head, tn)
            exact, sib = n_exact > 0, bool(sibs)
            tier = self.policy.tier_for(p, hints.get(normalize_url(p.url)))
            score = (0.9 if exact else 0.2) * (1.0 if tier == "A" else 0.8 if tier == "B" else 0.6) * (0.7 if sib and not exact else 1.0)
            has_var_conflict = False
            if axes:
                temp_anchor = Anchor(
                    brand=h.brand,
                    model=h.model,
                    model_normalized=h.model_normalized,
                    identifiers=ids,
                    category=h.category,
                    variant_axes=axes,
                    canonical_name=" ".join(x for x in [h.brand, h.model] if x),
                    confidence=0.5,
                )
                _, verdicts, score_mult, _ = evaluate_variant_axes(p, temp_anchor, title=title, tier=tier)
                score *= score_mult
                has_var_conflict = any(v in ("conflict_head", "conflict_body") for v in verdicts.values())
            cands.append((p, ids, title, score, tier, has_var_conflict))
        # cluster by identifiers / exact model
        key_ids: dict[str, Identifiers] = {}
        support: dict[str, list[str]] = defaultdict(list)
        score_sum: dict[str, float] = defaultdict(float)
        for p, ids, title, score, tier, has_var_conflict in cands:
            key = ids.mpn and normalize_model(ids.mpn) or (ids.gtins[0] if ids.gtins else None) or ("MODEL:" + tn if score >= 0.5 else "OTHER:" + p.domain)
            key_ids.setdefault(key, Identifiers())
            key_ids[key].gtins = sorted(set(key_ids[key].gtins) | set(ids.gtins))
            key_ids[key].mpn = key_ids[key].mpn or ids.mpn
            support[key].append(p.url)
            score_sum[key] += score
        ranked = sorted(score_sum.items(), key=lambda kv: -kv[1])
        best_key, _best_score = (ranked[0] if ranked else (None, 0.0))
        ids = key_ids.get(best_key, Identifiers()) if best_key else Identifiers()
        for p, pids, title, score, tier, has_var_conflict in cands:
            if score >= 0.5 and not has_var_conflict:
                ids.gtins = sorted(set(ids.gtins) | set(pids.gtins))
                ids.mpn = ids.mpn or pids.mpn
        for g in h.identifiers.gtins:
            if g not in ids.gtins:
                ids.gtins.append(g)
        conf = min(0.99, 0.4 + 0.15 * len(support.get(best_key, []))) if best_key and not best_key.startswith("OTHER") else 0.2
        anchor = Anchor(
            brand=h.brand,
            model=h.model,
            model_normalized=h.model_normalized,
            identifiers=ids,
            category=h.category,
            variant_axes=axes,
            canonical_name=" ".join(x for x in [h.brand, h.model] if x),
            confidence=round(conf, 3),
            supporting_urls=support.get(best_key, []),
            alternatives=[{"key": k, "score": round(s, 2), "urls": support[k][:3]} for k, s in ranked[1:4] if not k.startswith("OTHER")],
            langs=["en"] + [l for l in ("de", "uk") if any(v.lang == l for v in h.variants)],
        )
        trace.log(f"anchor: {anchor.canonical_name} ids={ids.model_dump()} conf={conf:.2f} support={len(anchor.supporting_urls)}")
        if sink is None:
            self.on_event("anchor_found", anchor.model_dump())
        return anchor, pages

    def _open_target_section(self, category: str) -> Literal["attributes", "extra"]:
        mode = self.config.open_attributes_mode
        if mode == "attributes":
            return "attributes"
        if mode == "auto" and category == "generic":
            return "attributes"
        return "extra"

    @staticmethod
    def _text_mentions_spec(low_text: str, spec: AttrSpec) -> bool:
        terms = list(spec.synonyms) + list(spec.human.values()) + [spec.key.replace("_", " ")]
        return any(t and t.lower() in low_text for t in terms)

    # ---------- R2 ----------
    async def harvest(
        self,
        anchor: Anchor,
        pages: list[Page],
        hints: dict[str, str | None],
        trace: Trace,
        *,
        needed_fields: set[str] | None = None,
        llm_calls_left: list[int] | None = None,
        structured_cache: dict[str, dict[str, Any]] | None = None,
        page_matches_out: dict[str, EntityMatch] | None = None,
        page_tiers_out: dict[str, Tier] | None = None,
        page_kinds_out: dict[str, str] | None = None,
        llm_urls_out: set[str] | None = None,
        sibling_pages_out: list[Page] | None = None,
        custom_specs: list[AttrSpec] | None = None,
        extra_claims_out: list[Claim] | None = None,
        extra_raw_keys_out: dict[str, str] | None = None,
        open_obs_out: list[OpenObservation] | None = None,
        sink: EventSink | None = None,
        trace_builder: RunTraceBuilder | None = None,
    ) -> tuple[list[Claim], list[dict], list[dict]]:
        specs = spec_index(anchor.category, extra_specs=custom_specs)
        syn = synonym_index(anchor.category, extra_specs=custom_specs)
        exact_synonyms: set[str] = {_norm_match_key(s) for s, _ in syn}
        claims: list[Claim] = []
        offers, images = [], []

        def _record_open_candidate(
            key: str,
            raw: str,
            span: str,
            conf: float,
            ext: str,
            explicit_ctx: str | None,
            p: Page,
            m: EntityMatch,
            tier: Tier,
            spec_w: float,
            kind: str,
        ) -> None:
            if not (
                (extra_claims_out is not None or open_obs_out is not None)
                and (self.config.collect_extra or self.config.open_attributes)
                and is_valid_extra_candidate(key, raw, span, extractor=ext, page_kind=kind, tier=tier)
            ):
                return
            norm_key = normalize_extra_key(key)
            if not norm_key or norm_key in specs:
                return
            if extra_claims_out is not None and self.config.collect_extra:
                extra_claims_out.append(
                    Claim(
                        field=norm_key,
                        value=raw.strip(),
                        unit=None,
                        raw=raw,
                        span=span,
                        context=explicit_ctx,
                        url=p.url,
                        domain=p.domain,
                        tier=tier,
                        extractor=ext,
                        extractor_confidence=conf,
                        entity_match=m.score,
                        variant_ok=m.variant_ok,
                        snapshot=p.snapshot,
                        fetched_at=p.fetched_at,
                        page_specificity=spec_w,
                    )
                )
                if extra_raw_keys_out is not None:
                    extra_raw_keys_out.setdefault(norm_key, key.strip())
            if open_obs_out is not None and self.config.open_attributes:
                obs = _build_open_observation(
                    key,
                    raw,
                    url=p.url,
                    domain=p.domain,
                    tier=tier,
                    extractor=ext,
                    span=span,
                )
                if obs is not None:
                    open_obs_out.append(obs)
        ordered = sorted(
            pages,
            key=lambda p: (-TIER_PRIOR[self.policy.tier_for(p, hints.get(normalize_url(p.url)))], -(p.mime == "application/pdf")),
        )
        for p in ordered:
            st = self._structured_for(p, structured_cache)
            ids = Identifiers(gtins=st["identity"].get("gtins") or [], mpn=st["identity"].get("mpn"))
            tier = self.policy.tier_for(p, hints.get(normalize_url(p.url)))
            m = entity_match(p, anchor, ids, st["identity"].get("name") or "", tier=tier)
            kind = page_kind(p.html, p.text, structured=st)
            if page_matches_out is not None:
                page_matches_out[p.url] = m
            if page_tiers_out is not None:
                page_tiers_out[p.url] = tier
            if page_kinds_out is not None:
                page_kinds_out[p.url] = kind
            spec_w = 1.0 if kind in ("product", "document") else 0.6
            trace.log(f"page {p.domain} tier={tier} match={m.score} ({m.reason}) kind={kind}")
            if m.score < 0.5:
                if sibling_pages_out is not None and "only sibling model present" in m.reason:
                    sibling_pages_out.append(p)
                if sink is not None and trace_builder is not None:
                    rj = _reject_reason_from_match(m)
                    trace_builder.record_rejected(p.url, rj, m.reason, score=m.score)
                    await sink.emit(
                        "page_rejected",
                        {"url": p.url, "reason": rj, "detail": m.reason, "score": m.score},
                        stage="harvest",
                    )
                continue
            has_var_conflict = any(v in ("conflict_head", "conflict_body") for v in m.axes_verdict.values())
            if not has_var_conflict:
                for o in st["offers"]:
                    offers.append({**o, "url": p.url, "seller": o.get("seller") or p.domain, "as_of": p.fetched_at})
            images += [{"url": u, "source": p.domain, "entity_match": m.score} for u in st["images"][:3]]
            raw_pairs: list[tuple[str, str, str, float, str, str | None]] = []
            st_ext = st.get("extractor") or "jsonld"
            for k, v in st["raw_fields"].items():
                for k2, v2, span2, ctx2 in expand_kv_pair(k, v, f"{k}: {v}"):
                    raw_pairs.append((k2, v2, span2, 0.95, st_ext, ctx2))
            skip_kv = p.raw_json is not None and st_ext in ("wikidata_json", "icecat_json", "barcode_json") and bool(st["raw_fields"])
            if not skip_kv:
                for k, v, span in extract_kv(p.text):
                    for k2, v2, span2, ctx2 in expand_kv_pair(k, v, span):
                        raw_pairs.append((k2, v2, span2, 0.85 if p.mime == "text/html" else 0.9, "kv", ctx2))
            found_on_page: set[str] = set()
            for key, raw, _span, _conf, _ext, _explicit_ctx in raw_pairs:
                spec = specs.get(key) or map_key(key, syn)
                if spec is not None and normalize_value(raw, spec) is not None:
                    found_on_page.add(spec.key)
            if (
                self.llm.available()
                and (llm_calls_left is None or llm_calls_left[0] > 0)
                and m.score >= self.budget.llm_min_match
                and not any(v == "conflict_head" for v in m.axes_verdict.values())
                and len(p.text.strip()) >= 80
            ):
                missing_all = [s for k, s in specs.items() if k not in found_on_page]
                high_tier_or_pdf = tier in ("A", "B") or p.mime == "application/pdf"
                sparse = len(found_on_page) < self.budget.llm_sparse_threshold
                needed_missing = (needed_fields - found_on_page) if needed_fields else set()
                trigger_tier = high_tier_or_pdf and (sparse or bool(needed_missing))
                low_text = p.text.lower() if needed_missing else ""
                trigger_needed = bool(needed_missing) and any(
                    self._text_mentions_spec(low_text, specs[k]) for k in needed_missing if k in specs
                )
                if trigger_tier or trigger_needed:
                    if high_tier_or_pdf and sparse:
                        missing_specs = missing_all
                    elif needed_fields is not None:
                        missing_specs = [s for s in missing_all if s.key in needed_fields]
                    else:
                        missing_specs = missing_all
                    if missing_specs:
                        if llm_calls_left is not None:
                            llm_calls_left[0] -= 1
                        var_desc = " ".join(f"{k}={v}" for k, v in anchor.variant_axes.items())
                        target_name = f"{anchor.canonical_name} {var_desc}".strip() if var_desc else anchor.canonical_name
                        if llm_urls_out is not None:
                            llm_urls_out.add(p.url)
                        about, llm_claims = await self.llm.extract(p.text, target_name, missing_specs)
                        ext_id = getattr(self.llm, "id", "llm")
                        if about:
                            for c in llm_claims:
                                evidence = c.get("evidence", "")
                                if not evidence or not evidence_grounded(evidence, p.text):
                                    trace.log(f"reject {ext_id} {c.get('field')}={c.get('raw')!r} from {p.domain}: evidence not grounded in page text")
                                    continue
                                raw_pairs.append((c["field"], c["raw"], evidence, 0.7, ext_id, c.get("context")))
            for key, raw, span, conf, ext, explicit_ctx in raw_pairs:
                exact_spec = specs.get(key)
                spec = exact_spec or map_key(key, syn)
                if spec is None:
                    _record_open_candidate(key, raw, span, conf, ext, explicit_ctx, p, m, tier, spec_w, kind)
                    continue
                nv = normalize_value(raw, spec)
                if nv is None:
                    # Rescue compound keys that matched fuzzily via map_key but failed unit/type normalization
                    if exact_spec is None and _norm_match_key(key) not in exact_synonyms:
                        _record_open_candidate(key, raw, span, conf, ext, explicit_ctx, p, m, tier, spec_w, kind)
                    continue
                value, unit = nv
                ctx = explicit_ctx if explicit_ctx is not None else context_of(key, raw)
                if ctx == "package" and spec.key in ("length_mm", "width_mm", "height_mm"):
                    continue
                if spec.variant_specific and not variant_field_allowed(spec.key, m, anchor):
                    continue
                claims.append(
                    Claim(
                        field=spec.key,
                        value=value,
                        unit=unit,
                        raw=raw,
                        span=span,
                        context=ctx,
                        url=p.url,
                        domain=p.domain,
                        tier=tier,
                        extractor=ext,
                        extractor_confidence=conf,
                        entity_match=m.score,
                        variant_ok=m.variant_ok,
                        snapshot=p.snapshot,
                        fetched_at=p.fetched_at,
                        page_specificity=spec_w,
                    )
                )
        return claims, offers, images

    # ---------- extra resolution ----------
    def _resolve_extra(
        self,
        extra_claims: list[Claim],
        penalized_urls: set[str],
        category: str,
        source_w: dict[str, float],
    ) -> dict[str, ResolvedField]:
        if not extra_claims or not self.config.collect_extra:
            return {}
        by_key: dict[str, list[Claim]] = defaultdict(list)
        for c in extra_claims:
            if c.url in penalized_urls:
                continue
            by_key[c.field].append(c)
        resolved: dict[str, ResolvedField] = {}
        for ekey, ecs in sorted(by_key.items()):
            spec = infer_extra_spec(ekey, [c.raw for c in ecs])
            norm_ecs: list[Claim] = []
            for c in ecs:
                nv = normalize_value(c.raw, spec)
                if nv is None:
                    continue
                val, unit = nv
                norm_ecs.append(c.model_copy(update={"value": val, "unit": unit}))
            if not norm_ecs:
                continue
            rf = resolve_field(spec, norm_ecs, self.ledger, category, source_w)
            if self.config.calibrator is not None:
                rf = apply_calibration_to_field(rf, self.config.calibrator)
            if rf.status != "unknown":
                resolved[ekey] = rf
        return resolved

    # ---------- open-attribute resolution ----------
    def _resolve_open_attributes(
        self,
        open_obs: list[OpenObservation],
        extra_claims: list[Claim],
        penalized_urls: set[str],
        category: str,
        base_claims: list[Claim],
        base_specs: dict[str, AttrSpec],
        pages: list[Page],
        *,
        source_w_out: dict[str, float] | None = None,
        cluster_reasons_out: dict[str, set[str]] | None = None,
        extra_raw_keys_out: dict[str, str] | None = None,
    ) -> tuple[dict[str, ResolvedField], dict[str, AttrSpec], list[Claim], dict[str, ResolvedField]]:
        """Cluster and resolve open attributes.

        Returns ``(fields, promoted_specs, promoted_claims, extra_fields)``:
        - When ``_open_target_section(category) == "attributes"``: runs joint CRH
          ``truth_discovery(base_claims + open_claims, {**base_specs, **open_specs}, ...)``
          and promotes open fields with ``status != "unknown"`` into ``fields``/``promoted_specs``.
        - When ``_open_target_section(category) == "extra"``: votes ``base_claims`` alone
          without open-attribute influence and puts resolved open fields with
          ``status != "unknown"`` into ``extra_fields``.
        """
        page_texts = {p.url: p.text for p in pages}
        pages_by_url = {p.url: p for p in pages}
        filtered_obs = [obs for obs in open_obs if obs.url not in penalized_urls]
        filtered_extra = [c for c in extra_claims if c.url not in penalized_urls]

        if not self.config.open_attributes:
            reasons: dict[str, set[str]] = {}
            clusters_map = assign_clusters(
                base_claims + filtered_extra,
                page_texts=page_texts,
                policy=self.policy,
                reasons_out=reasons,
            )
            for c in base_claims:
                c.independence_cluster = clusters_map.get(c.url)
            for c in filtered_extra:
                c.independence_cluster = clusters_map.get(c.url)
            if cluster_reasons_out is not None:
                cluster_reasons_out.clear()
                cluster_reasons_out.update(reasons)
            local_w: dict[str, float] = {}
            base_fields = truth_discovery(
                base_claims,
                base_specs,
                self.ledger,
                category,
                weights_out=local_w,
                calibrator=self.config.calibrator,
            )
            if source_w_out is not None:
                source_w_out.clear()
                source_w_out.update(local_w)
            extra_fields = self._resolve_extra(filtered_extra, penalized_urls, category, local_w)
            return base_fields, {}, [], extra_fields

        target_section = self._open_target_section(category)
        open_clusters: list[OpenAttrCluster] = (
            cluster_open_attributes(filtered_obs, section=target_section) if filtered_obs else []
        )

        # Preserve extraction metadata from extra_claims where available
        meta_by_key: dict[tuple[str, str, str], Claim] = {}
        meta_by_url_raw: dict[tuple[str, str], Claim] = {}
        for ec in filtered_extra:
            rk = ec.raw.strip()
            meta_by_key[(ec.url, ec.field, rk)] = ec
            meta_by_url_raw[(ec.url, rk)] = ec

        open_specs: dict[str, AttrSpec] = {}
        open_claims_by_key: dict[str, list[Claim]] = {}
        open_claims: list[Claim] = []
        for cluster in open_clusters:
            ckey = cluster.canonical_key
            if ckey in base_specs:
                continue
            c_list: list[Claim] = []
            for obs in cluster.observations:
                nv = normalize_value(obs.raw_value, cluster.spec)
                if nv is not None:
                    val, unit = nv
                elif cluster.spec.kind == "string":
                    val, unit = obs.raw_value, None
                elif obs.kind == cluster.spec.kind and obs.unit == cluster.spec.unit:
                    val, unit = obs.value, obs.unit
                else:
                    continue
                meta_c = meta_by_key.get((obs.url, obs.norm_key, obs.raw_value)) or meta_by_url_raw.get(
                    (obs.url, obs.raw_value)
                )
                if meta_c is not None:
                    claim = meta_c.model_copy(update={"field": ckey, "value": val, "unit": unit})
                else:
                    page = pages_by_url.get(obs.url)
                    claim = Claim(
                        field=ckey,
                        value=val,
                        unit=unit,
                        raw=obs.raw_value,
                        span=obs.span or obs.raw_value,
                        context=None,
                        url=obs.url,
                        domain=obs.domain,
                        tier=obs.tier,
                        extractor=obs.extractor,
                        extractor_confidence=0.85,
                        entity_match=0.8,
                        variant_ok=True,
                        snapshot=page.snapshot if page else "",
                        fetched_at=page.fetched_at if page else now_iso(),
                        page_specificity=1.0,
                    )
                c_list.append(claim)
            if not c_list:
                continue
            open_specs[ckey] = cluster.spec
            open_claims_by_key[ckey] = c_list
            open_claims.extend(c_list)
            if extra_raw_keys_out is not None and cluster.observations:
                extra_raw_keys_out.setdefault(ckey, cluster.observations[0].raw_key)

        reasons = {}
        clusters_map = assign_clusters(
            base_claims + open_claims,
            page_texts=page_texts,
            policy=self.policy,
            reasons_out=reasons,
        )
        for c in base_claims:
            c.independence_cluster = clusters_map.get(c.url)
        for c in open_claims:
            c.independence_cluster = clusters_map.get(c.url)
        if cluster_reasons_out is not None:
            cluster_reasons_out.clear()
            cluster_reasons_out.update(reasons)

        local_w = {}
        if target_section == "attributes":
            joint_specs = {**base_specs, **open_specs}
            joint_claims = base_claims + open_claims
            joint_fields = truth_discovery(
                joint_claims,
                joint_specs,
                self.ledger,
                category,
                weights_out=local_w,
                calibrator=self.config.calibrator,
            )
            if source_w_out is not None:
                source_w_out.clear()
                source_w_out.update(local_w)
            promoted_specs: dict[str, AttrSpec] = {}
            out_fields: dict[str, ResolvedField] = {k: v for k, v in joint_fields.items() if k in base_specs}
            for key, spec in open_specs.items():
                rf = joint_fields.get(key)
                if rf is not None and rf.status != "unknown":
                    out_fields[key] = rf
                    promoted_specs[key] = spec
            promoted_claims = [c for c in open_claims if c.field in promoted_specs]
            return out_fields, promoted_specs, promoted_claims, {}

        # target_section == "extra": keep base core/attributes completely isolated
        base_fields = truth_discovery(
            base_claims,
            base_specs,
            self.ledger,
            category,
            weights_out=local_w,
            calibrator=self.config.calibrator,
        )
        if source_w_out is not None:
            source_w_out.clear()
            source_w_out.update(local_w)
        extra_fields: dict[str, ResolvedField] = {}
        for key, spec in sorted(open_specs.items()):
            rf = resolve_field(spec, open_claims_by_key[key], self.ledger, category, local_w)
            if self.config.calibrator is not None:
                rf = apply_calibration_to_field(rf, self.config.calibrator)
            if rf.status != "unknown":
                extra_fields[key] = rf
        return base_fields, {}, [], extra_fields

    # ---------- R3 ----------
    def holes(
        self,
        fields: dict[str, ResolvedField],
        specs: dict[str, AttrSpec],
        *,
        category: str | None = None,
        custom_specs: list[AttrSpec] | None = None,
        open_fields: dict[str, ResolvedField] | None = None,
        open_specs: dict[str, AttrSpec] | None = None,
    ) -> list[AttrSpec]:
        if category != "generic":
            out = []
            for key, spec in specs.items():
                rf = fields.get(key)
                if rf is None or rf.status in ("unknown", "single_source", "conflict"):
                    out.append((spec.weight * (1 - (rf.confidence if rf else 0.0)), spec))
            return [s for _, s in sorted(out, key=lambda t: -t[0])]

        custom_keys = {cs.key for cs in (custom_specs or ())}
        priority1: list[tuple[float, AttrSpec]] = []
        priority2: list[tuple[float, AttrSpec]] = []
        seen_keys: set[str] = set()

        for cs in (custom_specs or ()):
            rf = fields.get(cs.key)
            if rf is None or rf.status != "verified":
                priority1.append((cs.weight * (1 - (rf.confidence if rf else 0.0)), cs))
                seen_keys.add(cs.key)

        eff_open_specs = open_specs or {}
        eff_open_fields = open_fields or {}
        for key, spec in eff_open_specs.items():
            if key in seen_keys:
                continue
            rf = eff_open_fields.get(key) or fields.get(key)
            if rf is not None and rf.status in ("conflict", "single_source"):
                priority2.append((spec.weight * (1 - rf.confidence), spec))
                seen_keys.add(key)

        for key, spec in specs.items():
            if key in seen_keys:
                continue
            if key in _GENERIC_NOISY_CORE_HOLES and key not in custom_keys:
                continue
            rf = fields.get(key)
            if rf is not None and rf.status in ("conflict", "single_source"):
                priority2.append((spec.weight * (1 - rf.confidence), spec))
                seen_keys.add(key)

        priority1.sort(key=lambda t: -t[0])
        priority2.sort(key=lambda t: -t[0])
        return [s for _, s in priority1] + [s for _, s in priority2]

    # ---------- assemble ----------
    def assemble_output(
        self,
        anchor: Anchor,
        h: QueryHypothesis,
        specs: dict[str, AttrSpec],
        pages: list[Page],
        claims: list[Claim],
        fields: dict[str, ResolvedField],
        offers: list[dict[str, Any]],
        images: list[dict[str, Any]],
        lead_hints: dict[str, str | None],
        trace: Trace,
        rounds: int,
        mode: str,
        t0: float,
        cost_t0: float,
        *,
        run_id: str | None = None,
        extra: dict[str, ResolvedField] | None = None,
        extra_warnings: list[str] | None = None,
    ) -> Output:
        rid = run_id or ("run_" + uuid.uuid4().hex[:12])
        warnings = cross_field(fields, trace.events, claims=claims)
        identity = self._identity(anchor, pages, lead_hints, trace)
        warnings += check_identity(identity, trace.events)
        if extra_warnings:
            warnings.extend(extra_warnings)
        for c in sorted(self.registry.failed):
            err = self.registry.errors.get(c)
            warnings.append(f"connector {c} failed: {err}" if err else f"connector {c} failed")
        if len(pages) == 0 and self.registry.failed:
            warnings.append(
                "all web search connectors failed; configure SEARXNG_URL or a search API key "
                "(BRAVE_API_KEY / SERPER_API_KEY / TAVILY_API_KEY / EXA_API_KEY)"
            )
        core = {k: v for k, v in fields.items() if k in specs and specs[k].section == "core"}
        attrs = {k: v for k, v in fields.items() if k in specs and specs[k].section == "attributes"}
        for key, spec in specs.items():
            if key not in fields:
                (core if spec.section == "core" else attrs)[key] = ResolvedField(status="unknown")
        unresolved = []
        for key, rf in {**core, **attrs}.items():
            if rf.status in ("unknown", "conflict"):
                reason = ("no claims after %d round(s)" % rounds) if rf.status == "unknown" else self._conflict_reason(rf)
                unresolved.append(
                    Unresolved(
                        field=f"{specs[key].section}.{key}",
                        status=rf.status,
                        reason=reason,
                        candidates=rf.candidates,
                        search_log=trace.search_log.get(key, []),
                    )
                )
        meta = RunMeta(
            run_id=rid,
            mode=mode,
            rounds=rounds,
            duration_ms=int((time.monotonic() - t0) * 1000),
            cost_usd=round(self.llm.usage.cost_usd - cost_t0, 6),
            sources_consulted=len({p.domain for p in pages}),
            pages_fetched=len(pages),
            connectors_failed=sorted(self.registry.failed),
        )
        out = Output(
            identity=identity,
            core=core,
            attributes=attrs,
            extra=dict(extra) if extra else {},
            media={
                "images": images[:10],
                "documents": [
                    {"url": p.url, "kind": "datasheet", "snapshot": p.snapshot}
                    for p in pages
                    if p.mime == "application/pdf"
                ],
                "videos": [],
            },
            offers=offers,
            relations={"variants": [], "accessories": [], "compatible_with": [], "replaces": [], "replaced_by": []},
            unresolved=unresolved,
            warnings=warnings,
            meta=meta,
        )
        out.__dict__["_trace"] = trace.events
        return out

    # ---------- persistence helper ----------
    async def _persist_after_run(
        self,
        out: Output,
        h: QueryHypothesis,
        trace_dict: dict[str, Any],
        extra_fields: dict[str, ResolvedField],
        extra_raw_keys: dict[str, str],
        template_stats: dict[tuple[str, str], list[int]],
        *,
        existing_product_id: str | None = None,
    ) -> str | None:
        if self.storage is None:
            return existing_product_id
        product_id = existing_product_id
        ident = out.identity
        if ident.get("status") == "resolved":
            brand_rf = ident.get("brand")
            brand_val = brand_rf.get("value") if isinstance(brand_rf, dict) else getattr(brand_rf, "value", None)
            model_rf = ident.get("model")
            model_val = model_rf.get("value") if isinstance(model_rf, dict) else getattr(model_rf, "value", None)
            model_norm = ident.get("model_normalized") or h.model_normalized
            mpn_rf = ident.get("mpn")
            mpn_val = mpn_rf.get("value") if isinstance(mpn_rf, dict) else getattr(mpn_rf, "value", None)
            gtins_rf = ident.get("gtins")
            gtins_val = gtins_rf.get("value") if isinstance(gtins_rf, dict) else getattr(gtins_rf, "value", None)
            gtins = tuple(str(g) for g in gtins_val) if isinstance(gtins_val, (list, tuple)) else tuple(h.identifiers.gtins)
            axes: dict[str, str] = {}
            var_obj = ident.get("variant")
            if isinstance(var_obj, dict) and isinstance(var_obj.get("axes"), dict):
                for ak, av in var_obj["axes"].items():
                    val = av.get("value") if isinstance(av, dict) else getattr(av, "value", None)
                    if val is not None:
                        axes[str(ak)] = str(val)
            ckey = make_canonical_alias(brand_val, model_norm, axes)
            pid = existing_product_id or ("prod_" + uuid.uuid4().hex[:12])
            rec = ProductRecord(
                product_id=pid,
                canonical_key=ckey,
                canonical_name=str(ident.get("canonical_name") or ""),
                brand=str(brand_val) if brand_val else None,
                model=str(model_val) if model_val else None,
                model_normalized=str(model_norm) if model_norm else None,
                category=h.category,
                gtins=gtins,
                mpn=str(mpn_val) if mpn_val else None,
                variant_axes=axes,
                created_at=out.meta.generated_at,
                updated_at=out.meta.generated_at,
            )
            aliases = _build_aliases(out, h, ckey)
            saved = await asyncio.to_thread(self.storage.upsert_product, rec, aliases)
            product_id = saved.product_id

        run_rec = _make_run_record(out, h.raw, product_id, trace_dict)
        await asyncio.to_thread(self.storage.save_run, run_rec)

        deltas = self.ledger.pop_deltas()
        if deltas:
            await asyncio.to_thread(self.storage.merge_ledger_deltas, deltas)

        if template_stats:
            rows = [(tid, cat, hv[0], hv[1]) for (tid, cat), hv in template_stats.items()]
            await asyncio.to_thread(self.storage.update_query_template_stats, rows)

        if extra_fields:
            ts = out.meta.generated_at
            ek_rows = [
                (
                    h.category,
                    extra_raw_keys.get(ekey, ekey),
                    ekey,
                    rf.raw[0] if rf.raw else rf.value,
                    ts,
                )
                for ekey, rf in extra_fields.items()
            ]
            await asyncio.to_thread(self.storage.record_extra_keys, ek_rows)

        return product_id

    async def _find_pkg_entry(
        self,
        h: QueryHypothesis,
        req_axes: dict[str, str],
    ) -> tuple[ProductRecord, RunRecord] | None:
        if self.storage is None:
            return None
        ckey = make_canonical_alias(h.brand, h.model_normalized, req_axes)
        rec = await asyncio.to_thread(
            self.storage.find_product,
            gtins=h.identifiers.gtins,
            mpn=h.identifiers.mpn,
            query=h.raw,
            canonical_key=ckey,
            required_variant_axes=req_axes,
        )
        if rec is None:
            return None
        runs = await asyncio.to_thread(self.storage.list_runs, product_id=rec.product_id, limit=1)
        if not runs:
            return None
        return rec, runs[0]

    # ---------- run ----------
    async def run_with_state(
        self,
        name: str,
        hints: dict | None = None,
        mode: str = "standard",
        *,
        use_pkg: bool | None = None,
        refresh: bool | None = None,
        schema: Any = None,
        on_event: Any = None,
    ) -> tuple[Output, dict[str, Any]]:
        t0 = time.monotonic()
        cost_t0 = self.llm.usage.cost_usd
        llm_calls_left = [self.budget.max_llm_calls]
        st_cache: dict[str, dict[str, Any]] = {}
        page_matches: dict[str, EntityMatch] = {}
        page_tiers: dict[str, Tier] = {}
        page_kinds: dict[str, str] = {}
        llm_extracted_urls: set[str] = set()
        sibling_pages: list[Page] = []
        raw_valid_claims: list[Claim] = []
        extra_claims: list[Claim] = []
        extra_raw_keys: dict[str, str] = {}
        open_obs: list[OpenObservation] = []
        penalized_urls: set[str] = set()
        logged_neg_urls: set[str] = set()
        template_stats: dict[tuple[str, str], list[int]] = {}
        extra_warnings: list[str] = []
        trace = Trace()
        run_id = "run_" + uuid.uuid4().hex[:12]

        eff_refresh = self.config.refresh if refresh is None else refresh
        eff_mode = "refresh" if eff_refresh else mode
        eff_use_pkg = self.config.use_pkg if use_pkg is None else use_pkg
        eff_schema = self.config.custom_schema if schema is None else schema
        eff_cb = on_event if on_event is not None else self.on_event
        sink = EventSink(run_id, eff_cb)
        trace_builder = RunTraceBuilder(run_id, name, mode=eff_mode)

        try:
            await sink.emit("run_started", {"query": name, "mode": eff_mode, "run_id": run_id}, stage="understand")
            await sink.emit("stage_changed", {"stage": "understand"}, stage="understand")

            h = understand(name, hints)
            trace_builder.category = h.category
            trace.log(f"understand: brand={h.brand} model={h.model} category={h.category} variant={h.variant_tokens}")

            custom_specs = parse_custom_schema(eff_schema)
            specs = spec_index(h.category, extra_specs=custom_specs)
            syn = synonym_index(h.category, extra_specs=custom_specs)
            req_axes = _canonical_req_axes(h.variant_tokens)

            # PKG-first lookup
            pkg_entry: tuple[ProductRecord, RunRecord] | None = None
            if self.storage is not None and eff_use_pkg and eff_mode != "refresh":
                pkg_entry = await self._find_pkg_entry(h, req_axes)
                if pkg_entry is not None:
                    rec, latest_run = pkg_entry
                    run_ts = _parse_iso_ts(latest_run.created_at)
                    rec_ts = _parse_iso_ts(rec.updated_at)
                    ts_candidates = [t for t in (run_ts, rec_ts) if t is not None]
                    ts = max(ts_candidates) if ts_candidates else None
                    fresh = ts is not None and (time.time() - ts) <= self.config.pkg_ttl_seconds
                    if fresh:
                        try:
                            cached_out = Output.model_validate_json(latest_run.doc_json)
                        except Exception:
                            cached_out = None
                        if cached_out is not None and _has_all_custom_fields(cached_out, custom_specs):
                            trace_builder.served_from_pkg = True
                            trace_builder.pkg_product_id = rec.product_id
                            await sink.emit(
                                "pkg_hit",
                                {
                                    "served_from_cache": True,
                                    "product_id": rec.product_id,
                                    "cached_run_id": latest_run.run_id,
                                },
                                stage="understand",
                            )
                            cached_out.meta.run_id = run_id
                            cached_out.meta.mode = eff_mode
                            cached_out.meta.rounds = 0
                            cached_out.meta.pages_fetched = 0
                            cached_out.meta.cost_usd = 0.0
                            cached_out.meta.duration_ms = int((time.monotonic() - t0) * 1000)
                            cached_out.meta.generated_at = now_iso()
                            warn_msg = f"pkg_cache_hit: product_id={rec.product_id} cached_run_id={latest_run.run_id}"
                            cached_out.warnings.append(warn_msg)
                            cached_out.__dict__["_trace"] = [f"pkg_cache_hit: product_id={rec.product_id}"]
                            run_trace = trace_builder.build()
                            cached_out.__dict__["_run_trace"] = run_trace
                            await asyncio.to_thread(
                                self.storage.save_run,
                                _make_run_record(cached_out, h.raw, rec.product_id, run_trace),
                            )
                            await sink.emit(
                                "run_completed",
                                {
                                    "run_id": run_id,
                                    "mode": eff_mode,
                                    "served_from_pkg": True,
                                    "product_id": rec.product_id,
                                    "duration_ms": cached_out.meta.duration_ms,
                                },
                                stage="done",
                            )
                            state: dict[str, Any] = {
                                "hypothesis": h,
                                "anchor": _anchor_from_identity(cached_out.identity, h),
                                "specs": specs,
                                "pages": [],
                                "claims": [],
                                "fields": {**cached_out.core, **cached_out.attributes},
                                "warnings": list(cached_out.warnings),
                                "unresolved": list(cached_out.unresolved),
                                "offers": list(cached_out.offers),
                                "images": list(cached_out.media.get("images", [])),
                                "trace": trace,
                                "run_trace": run_trace,
                                "rounds": 0,
                                "lead_hints": {},
                                "structured_cache": st_cache,
                                "page_matches": page_matches,
                                "page_tiers": page_tiers,
                                "page_kinds": page_kinds,
                                "llm_extracted_urls": llm_extracted_urls,
                                "mode": eff_mode,
                                "served_from_pkg": True,
                                "pkg_product_id": rec.product_id,
                            }
                            return cached_out, state

            # Load persisted ledger entries before truth_discovery
            if self.storage is not None:
                ledger_rows = await asyncio.to_thread(self.storage.load_ledger, h.category)
                if ledger_rows:
                    self.ledger.load_entries(ledger_rows)

            # Refresh mode with existing PKG entry
            if eff_mode == "refresh" and self.storage is not None:
                pkg_refresh = await self._find_pkg_entry(h, req_axes)
                if pkg_refresh is not None:
                    rec, latest_run = pkg_refresh
                    prev_out = None
                    try:
                        prev_out = Output.model_validate_json(latest_run.doc_json)
                    except Exception:
                        prev_out = None
                    if prev_out is not None:
                        trace_builder.pkg_product_id = rec.product_id
                        await sink.emit(
                            "pkg_hit",
                            {
                                "served_from_cache": False,
                                "refresh": True,
                                "product_id": rec.product_id,
                                "cached_run_id": latest_run.run_id,
                            },
                            stage="refresh",
                        )
                        await sink.emit("stage_changed", {"stage": "refresh"}, stage="refresh")
                        anchor = _anchor_from_identity(prev_out.identity, h)
                        hq = [v for v in h.variants if v.purpose in ("anchor", "harvest")]
                        await self._emit_queries(
                            sink, trace_builder, hq, round_num=1, stage="refresh", template_stats=template_stats, category=h.category
                        )
                        lookup_ids = _lookup_ids(anchor.identifiers, anchor.brand, anchor.model)
                        ref_search = await self._bounded_search(
                            hq, t0, trace, label="refresh search", warnings_out=extra_warnings
                        )
                        ref_lookup = await self._bounded_lookup(
                            lookup_ids, t0, trace, label="refresh lookup", warnings_out=extra_warnings
                        )
                        leads = ref_search + ref_lookup
                        lead_hints: dict[str, str | None] = {normalize_url(l.url): l.tier_hint for l in leads}
                        urls = [l.url for l in leads][: self.budget.max_pages]
                        pages = await self._fetch_pages(
                            urls,
                            sink,
                            trace_builder,
                            stage="refresh",
                            bypass_cache=True,
                            lead_hints=lead_hints,
                        )
                        claims, fresh_offers, images = await self.harvest(
                            anchor,
                            pages,
                            lead_hints,
                            trace,
                            llm_calls_left=llm_calls_left,
                            structured_cache=st_cache,
                            page_matches_out=page_matches,
                            page_tiers_out=page_tiers,
                            page_kinds_out=page_kinds,
                            llm_urls_out=llm_extracted_urls,
                            sibling_pages_out=sibling_pages,
                            custom_specs=custom_specs,
                            extra_claims_out=extra_claims,
                            extra_raw_keys_out=extra_raw_keys,
                            open_obs_out=open_obs,
                            sink=sink,
                            trace_builder=trace_builder,
                        )
                        raw_valid_claims = prefilter_claims(claims, specs, trace.events)
                        cluster_reasons: dict[str, set[str]] = {}
                        source_w: dict[str, float] = {}
                        new_fields, promoted_specs, promoted_claims, extra_fields = self._resolve_open_attributes(
                            open_obs,
                            extra_claims,
                            penalized_urls,
                            h.category,
                            raw_valid_claims,
                            specs,
                            pages,
                            source_w_out=source_w,
                            cluster_reasons_out=cluster_reasons,
                            extra_raw_keys_out=extra_raw_keys,
                        )
                        trace_builder.copy_clusters = {k: sorted(v) for k, v in cluster_reasons.items()}
                        effective_specs = {**specs, **promoted_specs}
                        prev_fields = {**prev_out.core, **prev_out.attributes}
                        for pk, pf in prev_out.attributes.items():
                            if pk not in effective_specs and pf.status == "verified":
                                effective_specs[pk] = AttrSpec(key=pk, section="attributes", kind="string", weight=0.6)
                        merged_fields: dict[str, ResolvedField] = {}
                        for k in effective_specs:
                            pf = prev_fields.get(k)
                            nf = new_fields.get(k)
                            if pf is not None and pf.status == "verified":
                                merged_fields[k] = pf
                            elif nf is not None:
                                merged_fields[k] = nf
                            elif pf is not None:
                                merged_fields[k] = pf
                        for ek, erf in prev_out.extra.items():
                            if ek not in extra_fields and erf.status == "verified":
                                extra_fields[ek] = erf
                        out = self.assemble_output(
                            anchor,
                            h,
                            effective_specs,
                            pages,
                            raw_valid_claims + promoted_claims,
                            merged_fields,
                            fresh_offers,
                            images or list(prev_out.media.get("images", [])),
                            lead_hints,
                            trace,
                            1,
                            "refresh",
                            t0,
                            cost_t0,
                            run_id=run_id,
                            extra=extra_fields,
                            extra_warnings=extra_warnings,
                        )
                        out.identity = dict(prev_out.identity)
                        trace_builder.warnings = list(out.warnings)
                        trace_builder.connectors_failed = list(out.meta.connectors_failed)
                        trace_builder.log = list(trace.events)
                        trace_builder.record_round(1, {"mode": "refresh", "pages": len(pages), "claims": len(raw_valid_claims)})
                        run_trace = trace_builder.build()
                        out.__dict__["_run_trace"] = run_trace
                        persist_extra = {
                            **extra_fields,
                            **{k: merged_fields[k] for k in promoted_specs if k in merged_fields},
                        }
                        await self._persist_after_run(
                            out,
                            h,
                            run_trace,
                            persist_extra,
                            extra_raw_keys,
                            template_stats,
                            existing_product_id=rec.product_id,
                        )
                        await sink.emit(
                            "truth_resolved",
                            {"fields": {k: v.status for k, v in merged_fields.items()}},
                            stage="truth",
                        )
                        await sink.emit(
                            "run_completed",
                            {"run_id": run_id, "mode": "refresh", "product_id": rec.product_id, "duration_ms": out.meta.duration_ms},
                            stage="done",
                        )
                        state = {
                            "hypothesis": h,
                            "anchor": anchor,
                            "specs": effective_specs,
                            "pages": pages,
                            "claims": raw_valid_claims + promoted_claims,
                            "fields": merged_fields,
                            "warnings": list(out.warnings),
                            "unresolved": list(out.unresolved),
                            "offers": fresh_offers,
                            "images": images,
                            "trace": trace,
                            "run_trace": run_trace,
                            "rounds": 1,
                            "lead_hints": lead_hints,
                            "structured_cache": st_cache,
                            "page_matches": page_matches,
                            "page_tiers": page_tiers,
                            "page_kinds": page_kinds,
                            "llm_extracted_urls": llm_extracted_urls,
                            "mode": "refresh",
                            "extra": extra_fields,
                            "pkg_product_id": rec.product_id,
                        }
                        return out, state

            # Standard full pipeline
            await sink.emit("stage_changed", {"stage": "anchor"}, stage="anchor")
            anchor, pages = await self.anchor(
                h,
                trace,
                structured_cache=st_cache,
                sink=sink,
                trace_builder=trace_builder,
                t0=t0,
                warnings_out=extra_warnings,
            )
            lead_hints = {}
            await sink.emit("stage_changed", {"stage": "harvest"}, stage="harvest")
            hq = [v for v in h.variants if v.purpose in ("anchor", "harvest")]
            await self._emit_queries(
                sink, trace_builder, hq, round_num=1, stage="harvest", template_stats=template_stats, category=h.category
            )
            lookup_ids = _lookup_ids(anchor.identifiers, anchor.brand, anchor.model)
            harvest_search = await self._bounded_search(
                hq, t0, trace, label="harvest search", warnings_out=extra_warnings
            )
            harvest_lookup = await self._bounded_lookup(
                lookup_ids, t0, trace, label="harvest lookup", warnings_out=extra_warnings
            )
            leads = harvest_search + harvest_lookup
            for l in leads:
                lead_hints[normalize_url(l.url)] = l.tier_hint
            seen_urls = {p.url for p in pages}
            more_urls = [l.url for l in leads if l.url not in seen_urls][: self.budget.max_pages]
            more = await self._fetch_pages(
                more_urls, sink, trace_builder, stage="harvest", lead_hints=lead_hints
            )
            pages = pages + more
            claims, offers, images = await self.harvest(
                anchor,
                pages,
                lead_hints,
                trace,
                llm_calls_left=llm_calls_left,
                structured_cache=st_cache,
                page_matches_out=page_matches,
                page_tiers_out=page_tiers,
                page_kinds_out=page_kinds,
                llm_urls_out=llm_extracted_urls,
                sibling_pages_out=sibling_pages,
                custom_specs=custom_specs,
                extra_claims_out=extra_claims,
                extra_raw_keys_out=extra_raw_keys,
                open_obs_out=open_obs,
                sink=sink,
                trace_builder=trace_builder,
            )
            raw_valid_claims = prefilter_claims(claims, specs, trace.events)

            def _apply_neg() -> list[Claim]:
                if not sibling_pages:
                    return list(raw_valid_claims)
                neg_ev = build_negative_evidence(
                    sibling_pages,
                    specs,
                    syn,
                    lambda p: self._structured_for(p, st_cache),
                    category=h.category,
                )
                neg_logs: list[str] = []
                new_pen: set[str] = set()
                filtered = apply_negative_evidence(
                    raw_valid_claims,
                    neg_ev,
                    specs,
                    neg_logs,
                    category=h.category,
                    penalized_urls_out=new_pen,
                )
                for msg in neg_logs:
                    if msg not in logged_neg_urls:
                        logged_neg_urls.add(msg)
                        trace.events.append(msg)
                penalized_urls.update(new_pen)
                return filtered

            claims = _apply_neg()
            if eff_mode == "deep" and not anchor.identifiers.gtins and images and barcode_image_available():
                matched_imgs = sorted(
                    (im for im in images if (im.get("entity_match") or 0.0) >= 0.7 and im.get("url")),
                    key=lambda im: -(im.get("entity_match") or 0.0),
                )
                img_urls = [im["url"] for im in matched_imgs]
                if img_urls:
                    recovered = await recover_gtins_from_images(img_urls, self.fetcher, max_images=3)
                    for gtin, img_url in recovered:
                        if gtin not in anchor.identifiers.gtins:
                            anchor.identifiers.gtins.append(gtin)
                        trace.log(f"barcode_image: recovered GTIN {gtin} from {img_url}")
                    if recovered and not anchor.supporting_urls:
                        best_pages = [(u, pm.score) for u, pm in page_matches.items() if pm.score >= 0.7]
                        if best_pages:
                            best_pages.sort(key=lambda kv: -kv[1])
                            anchor.supporting_urls.append(best_pages[0][0])

            cluster_reasons: dict[str, set[str]] = {}
            source_w: dict[str, float] = {}
            fields, promoted_specs, promoted_claims, extra_fields = self._resolve_open_attributes(
                open_obs,
                extra_claims,
                penalized_urls,
                h.category,
                claims,
                specs,
                pages,
                source_w_out=source_w,
                cluster_reasons_out=cluster_reasons,
                extra_raw_keys_out=extra_raw_keys,
            )
            trace_builder.record_round(1, {"claims": len(claims), "pages": len(pages), "fields": {k: v.status for k, v in fields.items()}})
            await sink.emit("round_completed", {"round": 1, "fields": {k: v.status for k, v in fields.items()}}, stage="harvest")
            rounds = 1
            prev_conf = {k: f.confidence for k, f in fields.items()}

            # hole-driven rounds
            while rounds < self.budget.max_rounds and (time.monotonic() - t0) < self.budget.max_seconds:
                open_fields = {k: v for k, v in fields.items() if k in promoted_specs} if (self.config.open_attributes and h.category == "generic") else None
                holes = self.holes(
                    fields,
                    specs,
                    category=h.category,
                    custom_specs=custom_specs,
                    open_fields=open_fields,
                    open_specs=promoted_specs if open_fields is not None else None,
                )[:10]
                queries: list[QueryVariant] = []
                if h.category == "generic":
                    non_empty_attrs = sum(
                        1
                        for k, rf in fields.items()
                        if rf.status != "unknown"
                        and ((k in specs and specs[k].section == "attributes") or k in promoted_specs)
                    )
                    if non_empty_attrs < 4:
                        for q in generic_discovery_queries(
                            anchor.brand,
                            anchor.model or h.raw,
                            mpn=anchor.identifiers.mpn,
                            langs=anchor.langs,
                        ):
                            queries.append(q)
                            trace.search_log["_generic_discovery"].append(q.text)
                if not holes and not queries:
                    break
                for spec in holes:
                    for q in hole_queries(
                        anchor.brand,
                        anchor.model or h.raw,
                        anchor.identifiers.mpn,
                        spec.key,
                        h.category,
                        anchor.langs,
                        spec=spec,
                    )[:2]:
                        queries.append(q)
                        trace.search_log[spec.key].append(q.text)
                await self._emit_queries(
                    sink, trace_builder, queries, round_num=rounds + 1, stage="harvest", template_stats=template_stats, category=h.category
                )
                new_leads = await self._bounded_search(
                    queries, t0, trace, label=f"round {rounds + 1} search", warnings_out=extra_warnings
                )
                for l in new_leads:
                    lead_hints.setdefault(normalize_url(l.url), l.tier_hint)
                urls = [l.url for l in new_leads if l.url not in {p.url for p in pages}]
                if not urls:
                    trace.log(f"round {rounds + 1}: no new leads for holes {[s.key for s in holes]}")
                    break
                new_pages = await self._fetch_pages(
                    urls[: self.budget.max_pages], sink, trace_builder, stage="harvest", lead_hints=lead_hints
                )
                pages += new_pages
                nc, no, ni = await self.harvest(
                    anchor,
                    new_pages,
                    lead_hints,
                    trace,
                    needed_fields={s.key for s in holes},
                    llm_calls_left=llm_calls_left,
                    structured_cache=st_cache,
                    page_matches_out=page_matches,
                    page_tiers_out=page_tiers,
                    page_kinds_out=page_kinds,
                    llm_urls_out=llm_extracted_urls,
                    sibling_pages_out=sibling_pages,
                    custom_specs=custom_specs,
                    extra_claims_out=extra_claims,
                    extra_raw_keys_out=extra_raw_keys,
                    open_obs_out=open_obs,
                    sink=sink,
                    trace_builder=trace_builder,
                )
                nc = prefilter_claims(nc, specs, trace.events)
                raw_valid_claims += nc
                claims = _apply_neg()
                offers += no
                images += ni
                cluster_reasons = {}
                source_w = {}
                fields, promoted_specs, promoted_claims, extra_fields = self._resolve_open_attributes(
                    open_obs,
                    extra_claims,
                    penalized_urls,
                    h.category,
                    claims,
                    specs,
                    pages,
                    source_w_out=source_w,
                    cluster_reasons_out=cluster_reasons,
                    extra_raw_keys_out=extra_raw_keys,
                )
                rounds += 1
                conf = {k: f.confidence for k, f in fields.items()}
                gain = sum(abs(conf[k] - prev_conf.get(k, 0.0)) for k in conf)
                trace.log(f"round {rounds}: +{len(nc)} claims, gain={gain:.3f}")
                trace_builder.record_round(rounds, {"new_claims": len(nc), "gain": round(gain, 3)})
                await sink.emit("round_completed", {"round": rounds, "gain": gain}, stage="harvest")
                prev_conf = conf
                if gain < self.budget.gain_eps:
                    break

            await sink.emit("stage_changed", {"stage": "truth"}, stage="truth")
            trace_builder.copy_clusters = {k: sorted(v) for k, v in cluster_reasons.items()}

            effective_specs = {**specs, **promoted_specs}
            effective_claims = claims + promoted_claims

            # judge unresolved conflicts before assembly
            if self.judge is not None and self.judge.available():
                await sink.emit("stage_changed", {"stage": "judge"}, stage="judge")
                pending_judged: list[tuple[str, dict[str, Any]]] = []

                def _on_judged(field_key: str, decision: dict[str, Any]) -> None:
                    pending_judged.append((field_key, decision))

                fields = await self.judge.adjudicate_conflicts(
                    anchor.canonical_name,
                    fields,
                    effective_claims,
                    effective_specs,
                    max_calls=self.budget.max_judge_calls,
                    trace=trace,
                    on_judged=_on_judged,
                )
                for fk, dec in pending_judged:
                    if self.config.calibrator is not None and fk in fields and dec.get("decision") != "abstain":
                        fields[fk] = apply_calibration_to_field(fields[fk], self.config.calibrator)
                        dec = {**dec, "confidence": fields[fk].confidence}
                    trace_builder.record_judge(
                        fk,
                        dec.get("decision", "abstain"),
                        chosen_value=dec.get("chosen_value"),
                        status=dec.get("status"),
                        confidence=dec.get("confidence"),
                        reason=dec.get("reason"),
                        candidates_count=dec.get("candidates_count"),
                    )
                    await sink.emit("conflict_judged", dec, stage="judge")

            offers = [o for o in offers if o.get("url") not in penalized_urls]

            await sink.emit(
                "truth_resolved",
                {"fields": {k: v.status for k, v in fields.items()}, "extra_count": len(extra_fields)},
                stage="truth",
            )

            # guard + assemble
            await sink.emit("stage_changed", {"stage": "assemble"}, stage="assemble")
            out = self.assemble_output(
                anchor,
                h,
                effective_specs,
                pages,
                effective_claims,
                fields,
                offers,
                images,
                lead_hints,
                trace,
                rounds,
                eff_mode,
                t0,
                cost_t0,
                run_id=run_id,
                extra=extra_fields,
                extra_warnings=extra_warnings,
            )

            # learn: ledger update
            claims_by_field: dict[str, list[Claim]] = defaultdict(list)
            for c in effective_claims:
                claims_by_field[c.field].append(c)
            canonical_ctx_by_field: dict[str, str | None] = {
                f: active_canonical_context(effective_specs[f], fcs)
                for f, fcs in claims_by_field.items()
                if f in effective_specs
            }
            from .normalize import equivalent
            for c in effective_claims:
                rf = fields.get(c.field)
                if not rf or rf.status not in ("verified", "single_source"):
                    continue
                if rf.resolution is not None and rf.resolution.method == "judge":
                    continue
                if is_secondary_context_claim(c, canonical_ctx_by_field.get(c.field)):
                    continue
                if c.field in effective_specs:
                    self.ledger.update(c.domain, h.category, c.field, equivalent(rf.value, c.value, effective_specs[c.field]))

            # Update template hit stats (at least one verified field produced)
            if template_stats and any(rf.status == "verified" for rf in fields.values()):
                for key in template_stats:
                    template_stats[key][0] += 1

            trace_builder.field_evidence_summary = {
                k: {"status": v.status, "confidence": v.confidence, "sources": len(v.sources)}
                for k, v in fields.items()
            }
            trace_builder.warnings = list(out.warnings)
            trace_builder.connectors_failed = list(out.meta.connectors_failed)
            trace_builder.log = list(trace.events)
            run_trace = trace_builder.build()
            out.__dict__["_run_trace"] = run_trace

            persist_extra = {
                **extra_fields,
                **{k: fields[k] for k in promoted_specs if k in fields},
            }
            saved_pid = await self._persist_after_run(
                out, h, run_trace, persist_extra, extra_raw_keys, template_stats
            )

            await sink.emit(
                "run_completed",
                {
                    "run_id": run_id,
                    "mode": eff_mode,
                    "rounds": rounds,
                    "pages_fetched": len(pages),
                    "duration_ms": out.meta.duration_ms,
                    "product_id": saved_pid,
                },
                stage="done",
            )

            state = {
                "hypothesis": h,
                "anchor": anchor,
                "specs": effective_specs,
                "pages": pages,
                "claims": effective_claims,
                "fields": fields,
                "warnings": list(out.warnings),
                "unresolved": list(out.unresolved),
                "offers": offers,
                "images": images,
                "trace": trace,
                "run_trace": run_trace,
                "rounds": rounds,
                "lead_hints": lead_hints,
                "structured_cache": st_cache,
                "page_matches": page_matches,
                "page_tiers": page_tiers,
                "page_kinds": page_kinds,
                "llm_extracted_urls": llm_extracted_urls,
                "mode": eff_mode,
                "extra": extra_fields,
                "pkg_product_id": saved_pid,
            }
            return out, state
        except Exception as exc:
            await sink.emit("run_error", {"run_id": run_id, "error": str(exc), "error_type": type(exc).__name__}, stage="error")
            raise
        finally:
            if not getattr(self.llm, "_managed_externally", False):
                await self.llm.aclose()

    async def run(
        self,
        name: str,
        hints: dict | None = None,
        mode: str = "standard",
        *,
        use_pkg: bool | None = None,
        refresh: bool | None = None,
        schema: Any = None,
        on_event: Any = None,
    ) -> Output:
        out, _ = await self.run_with_state(
            name,
            hints=hints,
            mode=mode,
            use_pkg=use_pkg,
            refresh=refresh,
            schema=schema,
            on_event=on_event,
        )
        return out

    def _identity(self, anchor: Anchor, pages: list[Page], hints: dict, trace: Trace) -> dict:
        def fld(value, urls: list[str], tier="A", snippet="") -> ResolvedField:
            refs = []
            for u in urls[:3]:
                p = next((p for p in pages if p.url == u), None)
                if p:
                    refs.append(
                        SourceRef(
                            url=u,
                            tier=self.policy.tier_for(p, hints.get(normalize_url(u))),
                            snippet=snippet or str(value),
                            fetched_at=p.fetched_at,
                            snapshot=p.snapshot,
                        )
                    )
            st = "verified" if len(refs) >= 2 or any(r.tier == "A" for r in refs) else "single_source" if refs else "unknown"
            return ResolvedField(
                value=value,
                status=st,
                confidence=0.95 if st == "verified" else 0.7 if refs else 0.0,
                sources=refs,
                resolution=Resolution(method="identifier" if refs else "none", independent_votes=len(refs), margin=1.0),
            )

        sup = anchor.supporting_urls
        return {
            "status": "resolved" if anchor.confidence >= 0.6 else "resolved_with_ambiguity" if anchor.confidence >= 0.4 else "unresolved",
            "confidence": anchor.confidence,
            "brand": fld(anchor.brand, sup),
            "model": fld(anchor.model, sup),
            "model_normalized": anchor.model_normalized,
            "variant": {"axes": {k: fld(v, sup) for k, v in anchor.variant_axes.items()}},
            "mpn": fld(anchor.identifiers.mpn, sup) if anchor.identifiers.mpn else ResolvedField(status="unknown"),
            "gtins": fld(anchor.identifiers.gtins, sup) if anchor.identifiers.gtins else ResolvedField(status="unknown"),
            "category_path": category_path(anchor.category),
            "canonical_name": anchor.canonical_name,
            "aliases": [],
            "lifecycle": {},
            "alternatives_considered": anchor.alternatives,
        }

    @staticmethod
    def _conflict_reason(rf: ResolvedField) -> str:
        parts = []
        for c in rf.candidates[:3]:
            parts.append(f"{c.value}{' ' + c.unit if c.unit else ''} ({c.score:.2f}; {len(c.sources)} page(s){'; ' + c.rejected_reason if c.rejected_reason else ''})")
        reason = "candidates: " + " vs ".join(parts)
        if rf.resolution and rf.resolution.judge_reason:
            reason += f" | judge: {rf.resolution.judge_reason}"
        return reason


async def resolve(
    name: str,
    registry: ConnectorRegistry,
    fetcher: Fetcher,
    *,
    config: PipelineConfig | None = None,
    storage: PTEStorage | None = None,
    use_pkg: bool | None = None,
    refresh: bool | None = None,
    schema: Any = None,
    on_event: Any = None,
    **kw,
) -> Output:
    run_kw: dict[str, Any] = {k: v for k, v in kw.items() if k in ("hints", "mode")}
    pipe_kw: dict[str, Any] = {k: v for k, v in kw.items() if k not in ("hints", "mode")}
    async with fetcher:
        return await Pipeline(
            registry,
            fetcher,
            storage=storage,
            config=config,
            on_event=on_event,
            **pipe_kw,
        ).run(
            name,
            use_pkg=use_pkg,
            refresh=refresh,
            schema=schema,
            on_event=on_event,
            **run_kw,
        )
