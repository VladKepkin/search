"""Orchestrator: R0 understand -> R1 anchor -> R2 harvest -> R3 hole-driven rounds -> R4 truth -> R5 guard -> R6 assemble/learn."""
from __future__ import annotations

import asyncio
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .connectors import WaybackConnector, target_wayback_domains
from .connectors.base import ConnectorRegistry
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
from .match import entity_match, evaluate_variant_axes, model_presence, variant_field_allowed
from .models import (TIER_PRIOR, Anchor, Claim, EntityMatch, Identifiers, Lead, Output, Page, QueryHypothesis, QueryVariant, ResolvedField, Resolution,
                     RunMeta, SourceRef, Tier, Unresolved)
from .normalize import normalize_value
from .ontology import BRAND_LEXICON, AttrSpec, category_path, map_key, spec_index, synonym_index
from .policy import DomainPolicy
from .query import hole_queries, normalize_model, understand
from .truth import Ledger, active_canonical_context, is_secondary_context_claim, truth_discovery

__all__ = ["Budget", "CONTEXT_HINTS", "Pipeline", "TIER_BY_DOMAIN", "Trace", "context_of", "map_key", "resolve", "tier_for"]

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


_ALL_BRAND_DOMAINS: frozenset[str] = frozenset(
    d.strip().lower().removeprefix("www.")
    for info in BRAND_LEXICON.values()
    for d in info.get("domains", ())
)


class Pipeline:
    def __init__(self, registry: ConnectorRegistry, fetcher: Fetcher, ledger: Ledger | None = None, llm: LLMExtractor | None = None,
                 budget: Budget | None = None, on_event: Callable[[str, Any], None] | None = None,
                 policy: DomainPolicy | None = None,
                 *, judge: ConflictJudge | None = None, enable_judge: bool = False):
        self.registry, self.fetcher = registry, fetcher
        self.ledger = ledger or Ledger()
        self.llm = llm or LLMExtractor()
        self.budget = budget or Budget()
        self.on_event = on_event or (lambda kind, data: None)
        if policy is not None:
            self.policy = policy
        elif TIER_BY_DOMAIN:
            self.policy = DomainPolicy.default().with_overrides(tiers=TIER_BY_DOMAIN)
        else:
            self.policy = DomainPolicy.default()
        self.enable_judge = enable_judge or (judge is not None)
        self.judge = judge if judge is not None else (ConflictJudge(self.llm) if enable_judge else None)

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

    # ---------- R1 ----------
    async def anchor(self, h: QueryHypothesis, trace: Trace, *,
                     structured_cache: dict[str, dict[str, Any]] | None = None) -> tuple[Anchor, list[Page]]:
        queries = [v for v in h.variants if v.purpose == "anchor"][:6]
        lookup_ids = _lookup_ids(h.identifiers, h.brand, h.model)
        leads = await self.registry.search_all(queries) + await self.registry.lookup_all(lookup_ids)
        for q in queries:
            trace.search_log["_anchor"].append(q.text)
        pages = await self.fetcher.fetch_many([l.url for l in leads][: self.budget.max_pages // 2])
        if (
            not self.fetcher.offline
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
                wb_leads = await self.registry.search_all(queries[:3])
                seen_urls = {p.url for p in pages}
                wb_urls = [l.url for l in wb_leads if normalize_url(l.url) not in seen_urls]
                if wb_urls:
                    leads = leads + wb_leads
                    pages = pages + await self.fetcher.fetch_many(wb_urls[: max(1, self.budget.max_pages // 4)])
        hints = {normalize_url(l.url): l.tier_hint for l in leads}
        axes = {t.split("=")[0]: t.split("=", 1)[1] for t in h.variant_tokens}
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
        # merge MODEL cluster into the identifier cluster it co-occurs with (pages carrying both)
        ranked = sorted(score_sum.items(), key=lambda kv: -kv[1])
        best_key, best_score = (ranked[0] if ranked else (None, 0.0))
        ids = key_ids.get(best_key, Identifiers()) if best_key else Identifiers()
        # absorb gtins/mpn seen on any exact-model page without variant conflict
        for p, pids, title, score, tier, has_var_conflict in cands:
            if score >= 0.5 and not has_var_conflict:
                ids.gtins = sorted(set(ids.gtins) | set(pids.gtins))
                ids.mpn = ids.mpn or pids.mpn
        for g in h.identifiers.gtins:
            if g not in ids.gtins:
                ids.gtins.append(g)
        conf = min(0.99, 0.4 + 0.15 * len(support.get(best_key, []))) if best_key and not best_key.startswith("OTHER") else 0.2
        anchor = Anchor(brand=h.brand, model=h.model, model_normalized=h.model_normalized, identifiers=ids, category=h.category, variant_axes=axes,
                        canonical_name=" ".join(x for x in [h.brand, h.model] if x), confidence=round(conf, 3),
                        supporting_urls=support.get(best_key, []),
                        alternatives=[{"key": k, "score": round(s, 2), "urls": support[k][:3]} for k, s in ranked[1:4] if not k.startswith("OTHER")],
                        langs=["en"] + [l for l in ("de", "uk") if any(v.lang == l for v in h.variants)])
        trace.log(f"anchor: {anchor.canonical_name} ids={ids.model_dump()} conf={conf:.2f} support={len(anchor.supporting_urls)}")
        self.on_event("anchor_found", anchor.model_dump())
        return anchor, pages

    @staticmethod
    def _text_mentions_spec(low_text: str, spec: AttrSpec) -> bool:
        terms = list(spec.synonyms) + list(spec.human.values()) + [spec.key.replace("_", " ")]
        return any(t and t.lower() in low_text for t in terms)

    # ---------- R2 ----------
    async def harvest(self, anchor: Anchor, pages: list[Page], hints: dict[str, str | None], trace: Trace, *,
                      needed_fields: set[str] | None = None,
                      llm_calls_left: list[int] | None = None,
                      structured_cache: dict[str, dict[str, Any]] | None = None,
                      page_matches_out: dict[str, EntityMatch] | None = None,
                      page_tiers_out: dict[str, Tier] | None = None,
                      page_kinds_out: dict[str, str] | None = None,
                      llm_urls_out: set[str] | None = None,
                      sibling_pages_out: list[Page] | None = None) -> tuple[list[Claim], list[dict], list[dict]]:
        specs = spec_index(anchor.category)
        syn = synonym_index(anchor.category)
        claims: list[Claim] = []
        offers, images = [], []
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
                continue
            has_var_conflict = any(v in ("conflict_head", "conflict_body") for v in m.axes_verdict.values())
            if not has_var_conflict:
                for o in st["offers"]:
                    offers.append({**o, "url": p.url, "seller": o.get("seller") or p.domain, "as_of": p.fetched_at})
            images += [{"url": u, "source": p.domain, "entity_match": m.score} for u in st["images"][:3]]
            raw_pairs: list[tuple[str, str, str, float, str, str | None]] = []  # key, raw, span, conf, extractor, explicit_ctx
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
                spec = specs.get(key) or map_key(key, syn)
                if spec is None:
                    continue
                nv = normalize_value(raw, spec)
                if nv is None:
                    continue
                value, unit = nv
                ctx = explicit_ctx if explicit_ctx is not None else context_of(key, raw)
                if ctx == "package" and spec.key in ("length_mm", "width_mm", "height_mm"):
                    continue
                if spec.variant_specific and not variant_field_allowed(spec.key, m, anchor):
                    continue
                claims.append(Claim(field=spec.key, value=value, unit=unit, raw=raw, span=span, context=ctx, url=p.url, domain=p.domain,
                                    tier=tier, extractor=ext, extractor_confidence=conf, entity_match=m.score, variant_ok=m.variant_ok,
                                    snapshot=p.snapshot, fetched_at=p.fetched_at, page_specificity=spec_w))
        return claims, offers, images

    # ---------- R3 ----------
    def holes(self, fields: dict[str, ResolvedField], specs: dict[str, AttrSpec]) -> list[AttrSpec]:
        out = []
        for key, spec in specs.items():
            rf = fields.get(key)
            if rf is None or rf.status in ("unknown", "single_source", "conflict"):
                out.append((spec.weight * (1 - (rf.confidence if rf else 0.0)), spec))
        return [s for _, s in sorted(out, key=lambda t: -t[0])]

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
    ) -> Output:
        rid = run_id or ("run_" + uuid.uuid4().hex[:12])
        warnings = cross_field(fields, trace.events, claims=claims)
        identity = self._identity(anchor, pages, lead_hints, trace)
        warnings += check_identity(identity, trace.events)
        warnings += [f"connector {c} failed" for c in sorted(self.registry.failed)]
        core = {k: v for k, v in fields.items() if specs[k].section == "core"}
        attrs = {k: v for k, v in fields.items() if specs[k].section == "attributes"}
        for key, spec in specs.items():
            if key not in fields:
                (core if spec.section == "core" else attrs)[key] = ResolvedField(status="unknown")
        unresolved = []
        for key, rf in {**core, **attrs}.items():
            if rf.status in ("unknown", "conflict"):
                reason = ("no claims after %d round(s)" % rounds) if rf.status == "unknown" else self._conflict_reason(rf)
                unresolved.append(Unresolved(field=f"{specs[key].section}.{key}", status=rf.status, reason=reason, candidates=rf.candidates,
                                             search_log=trace.search_log.get(key, [])))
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
            extra={},
            media={"images": images[:10], "documents": [
                {"url": p.url, "kind": "datasheet", "snapshot": p.snapshot} for p in pages if p.mime == "application/pdf"], "videos": []},
            offers=offers,
            relations={"variants": [], "accessories": [], "compatible_with": [], "replaces": [], "replaced_by": []},
            unresolved=unresolved,
            warnings=warnings,
            meta=meta,
        )
        out.__dict__["_trace"] = trace.events
        return out

    # ---------- run ----------
    async def run_with_state(self, name: str, hints: dict | None = None, mode: str = "standard") -> tuple[Output, dict[str, Any]]:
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
        penalized_urls: set[str] = set()
        logged_neg_urls: set[str] = set()
        trace = Trace()
        run_id = "run_" + uuid.uuid4().hex[:12]
        try:
            h = understand(name, hints)
            trace.log(f"understand: brand={h.brand} model={h.model} category={h.category} variant={h.variant_tokens}")
            specs = spec_index(h.category)
            syn = synonym_index(h.category)
            anchor, pages = await self.anchor(h, trace, structured_cache=st_cache)
            lead_hints: dict[str, str | None] = {}
            # harvest leads: anchor pages + harvest queries + id lookups
            hq = [v for v in h.variants if v.purpose in ("anchor", "harvest")]
            lookup_ids = _lookup_ids(anchor.identifiers, anchor.brand, anchor.model)
            leads = await self.registry.search_all(hq) + await self.registry.lookup_all(lookup_ids)
            for l in leads:
                lead_hints[normalize_url(l.url)] = l.tier_hint
            seen_urls = {p.url for p in pages}
            more = await self.fetcher.fetch_many([l.url for l in leads if l.url not in seen_urls][: self.budget.max_pages])
            pages = pages + more
            claims, offers, images = await self.harvest(
                anchor, pages, lead_hints, trace,
                llm_calls_left=llm_calls_left,
                structured_cache=st_cache,
                page_matches_out=page_matches,
                page_tiers_out=page_tiers,
                page_kinds_out=page_kinds,
                llm_urls_out=llm_extracted_urls,
                sibling_pages_out=sibling_pages,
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
            if mode == "deep" and not anchor.identifiers.gtins and images and barcode_image_available():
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
            clusters = assign_clusters(claims, page_texts={p.url: p.text for p in pages}, policy=self.policy)
            for c in claims:
                c.independence_cluster = clusters.get(c.url)
            fields = truth_discovery(claims, specs, self.ledger, h.category)
            self.on_event("round_done", {"round": 1, "fields": {k: v.status for k, v in fields.items()}})
            rounds = 1
            prev_conf = {k: f.confidence for k, f in fields.items()}
            # hole-driven rounds
            while rounds < self.budget.max_rounds and (time.monotonic() - t0) < self.budget.max_seconds:
                holes = self.holes(fields, specs)[:10]
                if not holes:
                    break
                queries: list[QueryVariant] = []
                for spec in holes:
                    for q in hole_queries(anchor.brand, anchor.model or h.raw, anchor.identifiers.mpn, spec.key, h.category, anchor.langs)[:2]:
                        queries.append(q)
                        trace.search_log[spec.key].append(q.text)
                new_leads = await self.registry.search_all(queries)
                for l in new_leads:
                    lead_hints.setdefault(normalize_url(l.url), l.tier_hint)
                urls = [l.url for l in new_leads if l.url not in {p.url for p in pages}]
                if not urls:
                    trace.log(f"round {rounds + 1}: no new leads for holes {[s.key for s in holes]}")
                    break
                new_pages = await self.fetcher.fetch_many(urls[: self.budget.max_pages])
                pages += new_pages
                nc, no, ni = await self.harvest(
                    anchor, new_pages, lead_hints, trace,
                    needed_fields={s.key for s in holes},
                    llm_calls_left=llm_calls_left,
                    structured_cache=st_cache,
                    page_matches_out=page_matches,
                    page_tiers_out=page_tiers,
                    page_kinds_out=page_kinds,
                    llm_urls_out=llm_extracted_urls,
                    sibling_pages_out=sibling_pages,
                )
                nc = prefilter_claims(nc, specs, trace.events)
                raw_valid_claims += nc
                claims = _apply_neg()
                offers += no
                images += ni
                clusters = assign_clusters(claims, page_texts={p.url: p.text for p in pages}, policy=self.policy)
                for c in claims:
                    c.independence_cluster = clusters.get(c.url)
                fields = truth_discovery(claims, specs, self.ledger, h.category)
                rounds += 1
                conf = {k: f.confidence for k, f in fields.items()}
                gain = sum(abs(conf[k] - prev_conf.get(k, 0.0)) for k in conf)   # any movement (new evidence or new conflict) counts
                trace.log(f"round {rounds}: +{len(nc)} claims, gain={gain:.3f}")
                self.on_event("round_done", {"round": rounds, "gain": gain})
                prev_conf = conf
                if gain < self.budget.gain_eps:
                    break
            # judge unresolved conflicts before assembly
            if self.judge is not None and self.judge.available():
                fields = await self.judge.adjudicate_conflicts(
                    anchor.canonical_name,
                    fields,
                    claims,
                    specs,
                    max_calls=self.budget.max_judge_calls,
                    trace=trace,
                )
            offers = [o for o in offers if o.get("url") not in penalized_urls]
            # guard + assemble
            out = self.assemble_output(
                anchor, h, specs, pages, claims, fields, offers, images, lead_hints, trace, rounds, mode, t0, cost_t0,
                run_id=run_id,
            )
            # learn: ledger update
            claims_by_field: dict[str, list[Claim]] = defaultdict(list)
            for c in claims:
                claims_by_field[c.field].append(c)
            canonical_ctx_by_field: dict[str, str | None] = {
                f: active_canonical_context(specs[f], fcs)
                for f, fcs in claims_by_field.items()
                if f in specs
            }
            from .normalize import equivalent
            for c in claims:
                rf = fields.get(c.field)
                if not rf or rf.status not in ("verified", "single_source"):
                    continue
                if rf.resolution is not None and rf.resolution.method == "judge":
                    continue
                if is_secondary_context_claim(c, canonical_ctx_by_field.get(c.field)):
                    continue
                self.ledger.update(c.domain, h.category, c.field, equivalent(rf.value, c.value, specs[c.field]))
            state: dict[str, Any] = {
                "hypothesis": h,
                "anchor": anchor,
                "specs": specs,
                "pages": pages,
                "claims": claims,
                "fields": fields,
                "warnings": list(out.warnings),
                "unresolved": list(out.unresolved),
                "offers": offers,
                "images": images,
                "trace": trace,
                "rounds": rounds,
                "lead_hints": lead_hints,
                "structured_cache": st_cache,
                "page_matches": page_matches,
                "page_tiers": page_tiers,
                "page_kinds": page_kinds,
                "llm_extracted_urls": llm_extracted_urls,
                "mode": mode,
            }
            return out, state
        finally:
            if not getattr(self.llm, "_managed_externally", False):
                await self.llm.aclose()

    async def run(self, name: str, hints: dict | None = None, mode: str = "standard") -> Output:
        out, _ = await self.run_with_state(name, hints=hints, mode=mode)
        return out

    def _identity(self, anchor: Anchor, pages: list[Page], hints: dict, trace: Trace) -> dict:
        def fld(value, urls: list[str], tier="A", snippet="") -> ResolvedField:
            refs = []
            for u in urls[:3]:
                p = next((p for p in pages if p.url == u), None)
                if p:
                    refs.append(SourceRef(url=u, tier=self.policy.tier_for(p, hints.get(normalize_url(u))), snippet=snippet or str(value), fetched_at=p.fetched_at, snapshot=p.snapshot))
            st = "verified" if len(refs) >= 2 or any(r.tier == "A" for r in refs) else "single_source" if refs else "unknown"
            return ResolvedField(value=value, status=st, confidence=0.95 if st == "verified" else 0.7 if refs else 0.0, sources=refs,
                                 resolution=Resolution(method="identifier" if refs else "none", independent_votes=len(refs), margin=1.0))
        sup = anchor.supporting_urls
        return {
            "status": "resolved" if anchor.confidence >= 0.6 else "resolved_with_ambiguity" if anchor.confidence >= 0.4 else "unresolved",
            "confidence": anchor.confidence,
            "brand": fld(anchor.brand, sup), "model": fld(anchor.model, sup), "model_normalized": anchor.model_normalized,
            "variant": {"axes": {k: fld(v, sup) for k, v in anchor.variant_axes.items()}},
            "mpn": fld(anchor.identifiers.mpn, sup) if anchor.identifiers.mpn else ResolvedField(status="unknown"),
            "gtins": fld(anchor.identifiers.gtins, sup) if anchor.identifiers.gtins else ResolvedField(status="unknown"),
            "category_path": category_path(anchor.category), "canonical_name": anchor.canonical_name,
            "aliases": [], "lifecycle": {}, "alternatives_considered": anchor.alternatives,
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


async def resolve(name: str, registry: ConnectorRegistry, fetcher: Fetcher, **kw) -> Output:
    async with fetcher:
        return await Pipeline(registry, fetcher, **kw).run(name, **{k: v for k, v in kw.items() if k in ("hints", "mode")})
