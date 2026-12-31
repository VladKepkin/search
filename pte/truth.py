"""Truth Engine: equivalence classes -> independence-aware weighted voting (CRH-style iterations) -> statuses."""
from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from .calibration import apply_calibration_to_field
from .guard import grounded, in_range
from .models import TIER_PRIOR, Candidate, Claim, ResolvedField, Resolution, SourceRef
from .normalize import display_value, equivalent
from .ontology import AttrSpec

CANONICAL_CONTEXT_PRIORITY: dict[str, tuple[str, ...]] = {
    "weight_g": ("net_without_battery", "with_battery", "package"),
    "length_mm": ("net_without_battery", "with_battery", "package"),
    "width_mm": ("net_without_battery", "with_battery", "package"),
    "height_mm": ("net_without_battery", "with_battery", "package"),
}


def active_canonical_context(spec: AttrSpec, claims: Sequence[Claim]) -> str | None:
    priority = CANONICAL_CONTEXT_PRIORITY.get(spec.key)
    if not priority:
        return None
    present = {c.context for c in claims if c.context}
    for ctx in priority:
        if ctx in present:
            return ctx
    return None


def is_secondary_context_claim(c: Claim, canonical_ctx: str | None) -> bool:
    return bool(canonical_ctx and c.context and c.context != canonical_ctx)


@dataclass
class Group:
    value: object
    unit: str | None
    claims: list[Claim] = field(default_factory=list)
    score: float = 0.0

    @property
    def clusters(self) -> dict[str, list[Claim]]:
        d: dict[str, list[Claim]] = defaultdict(list)
        for c in self.claims:
            d[c.independence_cluster or c.url].append(c)
        return d


class Ledger:
    """Per (domain, category, field) Beta posterior of agreement with final truth."""

    def __init__(self):
        self.ab: dict[tuple[str, str, str], list[float]] = defaultdict(lambda: [1.0, 1.0])
        self._deltas: dict[tuple[str, str, str], list[float]] = defaultdict(lambda: [0.0, 0.0])

    def weight(self, domain: str, category: str, fld: str) -> float:
        a, b = self.ab[(domain, category, fld)]
        return a / (a + b)

    def update(self, domain: str, category: str, fld: str, agree: bool):
        idx = 0 if agree else 1
        key = (domain, category, fld)
        self.ab[key][idx] += 1.0
        self._deltas[key][idx] += 1.0

    def load_entries(self, rows: Sequence[tuple[str, str, str, float, float]]) -> None:
        for domain, category, fld, alpha, beta in rows:
            self.ab[(domain, category, fld)] = [float(alpha), float(beta)]

    def pop_deltas(self) -> dict[tuple[str, str, str], tuple[float, float]]:
        out = {
            k: (v[0], v[1])
            for k, v in self._deltas.items()
            if v[0] != 0.0 or v[1] != 0.0
        }
        self._deltas.clear()
        return out


SourceReliabilityLedger = Ledger


def local_weight(c: Claim, ledger: Ledger, category: str) -> float:
    return TIER_PRIOR[c.tier] * (2 * ledger.weight(c.domain, category, c.field)) * c.entity_match * c.extractor_confidence * c.page_specificity


def group_claims(claims: list[Claim], spec: AttrSpec) -> list[Group]:
    groups: list[Group] = []
    for c in sorted(claims, key=lambda c: (-TIER_PRIOR[c.tier], -c.entity_match, -c.extractor_confidence, c.url)):
        for g in groups:
            if equivalent(g.value, c.value, spec):
                g.claims.append(c)
                break
        else:
            groups.append(Group(value=c.value, unit=c.unit, claims=[c]))
    return groups


def _score_groups(groups: list[Group], ledger: Ledger, category: str, source_w: dict[str, float]) -> None:
    for g in groups:
        s = 0.0
        for _cl, cs in g.clusters.items():
            best = max(local_weight(c, ledger, category) * source_w.get(c.domain, 1.0) for c in cs)
            unique_urls = {c.url for c in cs}
            s += best * (1 + 0.1 * math.log(len(unique_urls)))   # copies add a little, not a lot
        g.score = s
    groups.sort(key=lambda g: -g.score)


def resolve_field(
    spec: AttrSpec,
    claims: list[Claim],
    ledger: Ledger,
    category: str,
    source_w: dict[str, float],
    calibrator: Any = None,
) -> ResolvedField:
    if not claims:
        return ResolvedField(status="unknown")
    canonical_ctx = active_canonical_context(spec, claims)
    primary_claims = claims if canonical_ctx is None else [c for c in claims if not is_secondary_context_claim(c, canonical_ctx)]
    secondary_claims = [] if canonical_ctx is None else [c for c in claims if is_secondary_context_claim(c, canonical_ctx)]

    primary_groups = group_claims(primary_claims, spec)
    _score_groups(primary_groups, ledger, category, source_w)
    primary_total = sum(g.score for g in primary_groups)
    if primary_total <= 0:
        return ResolvedField(status="unknown")

    win = primary_groups[0]
    margin = (win.score - (primary_groups[1].score if len(primary_groups) > 1 else 0.0)) / primary_total
    indep = len(win.clusters)
    tiers_win = {c.tier for c in win.claims}
    win_ctx_by_url: dict[str, set[str]] = defaultdict(set)
    for c in win.claims:
        if c.context:
            win_ctx_by_url[c.url].add(c.context)
    tier_a_against = any(
        c.tier == "A"
        and not (
            c.url in win_ctx_by_url
            and c.context
            and any(wc != c.context for wc in win_ctx_by_url[c.url])
        )
        for g in primary_groups[1:]
        for c in g.claims
    )

    # Group secondary claims separately per context in priority order, then alphabetically.
    secondary_by_ctx: dict[str, list[Claim]] = defaultdict(list)
    for c in secondary_claims:
        secondary_by_ctx[c.context or ""].append(c)
    prio = CANONICAL_CONTEXT_PRIORITY.get(spec.key, ())
    ordered_ctxs = [ctx for ctx in prio if ctx in secondary_by_ctx] + sorted(
        ctx for ctx in secondary_by_ctx if ctx not in prio
    )
    secondary_groups: list[tuple[str, Group]] = []
    for ctx in ordered_ctxs:
        ctx_groups = group_claims(secondary_by_ctx[ctx], spec)
        _score_groups(ctx_groups, ledger, category, source_w)
        for g in ctx_groups:
            secondary_groups.append((ctx, g))

    all_total = primary_total + sum(g.score for _, g in secondary_groups)

    def refs(g: Group) -> list[SourceRef]:
        seen, out = set(), []
        for c in sorted(g.claims, key=lambda c: (-TIER_PRIOR[c.tier], c.url)):
            if c.url in seen:
                continue
            seen.add(c.url)
            out.append(SourceRef(url=c.url, tier=c.tier, snippet=c.span[:300], fetched_at=c.fetched_at, snapshot=c.snapshot,
                                 independence_cluster=c.independence_cluster, entity_match=c.entity_match, extractor=c.extractor))
        return out

    primary_cands = [
        Candidate(
            value=display_value(g.value, spec),
            unit=g.unit,
            score=round(g.score / all_total, 3),
            sources=sorted({c.url for c in g.claims}),
            rejected_reason=None if g is win else _reject_reason(g, win),
        )
        for g in primary_groups
    ]
    secondary_cands = [
        Candidate(
            value=display_value(g.value, spec),
            unit=g.unit,
            score=round(g.score / all_total, 3),
            sources=sorted({c.url for c in g.claims}),
            rejected_reason=f"context {ctx} (canonical context is {canonical_ctx})",
        )
        for ctx, g in secondary_groups
    ]

    constraints_checked: list[str] = []
    if spec.kind == "number" and spec.range is not None and in_range(spec, win.value):
        constraints_checked.append("in_range")
    if win.claims and all(grounded(c.raw, c.span) for c in win.claims):
        constraints_checked.append("grounded")

    raw = sorted({c.raw for c in win.claims})
    contexts = {c.context for c in win.claims if c.context}
    base = dict(
        value=display_value(win.value, spec),
        unit=win.unit,
        raw=raw,
        sources=refs(win),
        candidates=primary_cands[1:] + secondary_cands,
        context=next(iter(contexts)) if len(contexts) == 1 else canonical_ctx,
        applies_to="variant" if spec.variant_specific else "shared_across_variants",
    )
    conf = min(0.99, 0.5 + 0.5 * margin) * (1.0 if indep >= 2 or "A" in tiers_win else 0.8)

    if "A" in tiers_win and not tier_a_against and margin >= 0.3:
        method = "tier_a_override" if indep == 1 else "weighted_vote"
        rf = ResolvedField(
            status="verified",
            confidence=round(max(conf, 0.9 if indep >= 2 else 0.86), 3),
            resolution=Resolution(method=method, independent_votes=indep, margin=round(margin, 3), constraints_checked=constraints_checked),
            **base,
        )
        return apply_calibration_to_field(rf, calibrator) if calibrator is not None else rf
    if indep >= 2 and margin >= 0.6 and not tier_a_against:
        rf = ResolvedField(
            status="verified",
            confidence=round(max(conf, 0.85), 3),
            resolution=Resolution(method="weighted_vote", independent_votes=indep, margin=round(margin, 3), constraints_checked=constraints_checked),
            **base,
        )
        return apply_calibration_to_field(rf, calibrator) if calibrator is not None else rf
    if len(primary_groups) == 1 and indep == 1:
        rf = ResolvedField(
            status="single_source",
            confidence=round(min(conf, 0.8), 3),
            resolution=Resolution(method="weighted_vote", independent_votes=1, margin=1.0, constraints_checked=constraints_checked),
            **base,
        )
        return apply_calibration_to_field(rf, calibrator) if calibrator is not None else rf
    # conflict
    rf = ResolvedField(
        status="conflict",
        value=None,
        unit=spec.unit or win.unit,
        raw=[],
        sources=[],
        candidates=primary_cands + secondary_cands,
        confidence=round(conf * 0.6, 3),
        resolution=Resolution(method="weighted_vote", independent_votes=indep, margin=round(margin, 3)),
        applies_to=base["applies_to"],
    )
    return apply_calibration_to_field(rf, calibrator) if calibrator is not None else rf


def _reject_reason(g: Group, win: Group) -> str:
    n = len({c.url for c in g.claims})
    k = len(g.clusters)
    ctx = {c.context for c in g.claims if c.context}
    parts = [f"outvoted ({k} independent vote{'s' if k != 1 else ''} from {n} page{'s' if n != 1 else ''})"]
    if k < n:
        parts.append("pages share an identical spec block (copy-chain)")
    if ctx and ctx != {c.context for c in win.claims if c.context}:
        parts.append(f"context {'/'.join(sorted(ctx))}")
    return "; ".join(parts)


def truth_discovery(
    claims: list[Claim],
    specs: dict[str, AttrSpec],
    ledger: Ledger,
    category: str,
    iters: int = 5,
    weights_out: dict[str, float] | None = None,
    calibrator: Any = None,
) -> dict[str, ResolvedField]:
    """CRH-style: alternate between field truths and per-domain agreement weights within this run."""
    by_field: dict[str, list[Claim]] = defaultdict(list)
    for c in claims:
        by_field[c.field].append(c)
    source_w: dict[str, float] = defaultdict(lambda: 1.0)
    result: dict[str, ResolvedField] = {}
    for _ in range(iters):
        result = {f: resolve_field(specs[f], cs, ledger, category, source_w) for f, cs in by_field.items() if f in specs}
        agree: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        for f, rf in result.items():
            if rf.status != "verified":
                continue
            spec = specs[f]
            canonical_ctx = active_canonical_context(spec, by_field[f])
            seen_domains: dict[str, bool] = {}
            for c in by_field[f]:
                if is_secondary_context_claim(c, canonical_ctx):
                    continue
                ok = equivalent(rf.value, c.value, spec)
                if c.domain not in seen_domains:
                    seen_domains[c.domain] = ok
                elif not ok:
                    seen_domains[c.domain] = False
            for d, ok in seen_domains.items():
                agree[d][0 if ok else 1] += 1
        new_w = {d: (1 + a) / (2 + a + b) * 2 for d, (a, b) in agree.items()}   # smoothed, in (0,2)
        all_domains = set(source_w) | set(new_w)
        converged = all(abs(new_w.get(d, 1.0) - source_w.get(d, 1.0)) < 1e-3 for d in all_domains)
        source_w = defaultdict(lambda: 1.0, new_w)
        if converged:
            break
    else:
        result = {f: resolve_field(specs[f], cs, ledger, category, source_w) for f, cs in by_field.items() if f in specs}
    if calibrator is not None:
        result = {f: apply_calibration_to_field(rf, calibrator) for f, rf in result.items()}
    if weights_out is not None:
        weights_out.clear()
        weights_out.update(source_w)
    return result
