"""Sibling spec fingerprinting and negative-evidence penalty against mis-attributed pages."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from .extract.structured import extract_structured, extract_structured_json
from .extract.tables import detect_context, expand_kv_pair, extract_kv
from .guard import grounded, in_range
from .models import Claim, Page
from .normalize import equivalent, normalize_value
from .ontology import CATEGORIES, AttrSpec, map_key
from .truth import CANONICAL_CONTEXT_PRIORITY, active_canonical_context, is_secondary_context_claim

DISCRIMINATIVE_FIELDS: dict[str, tuple[str, ...]] = {
    "tools/power_tools": (
        "voltage_v",
        "max_torque_hard_nm",
        "max_torque_soft_nm",
        "no_load_speed_rpm",
        "chuck_type",
        "weight_g",
    ),
    "electronics/smartphones": (
        "display_in",
        "battery_mah",
        "chipset",
        "ram_gb",
    ),
    "generic": (
        "weight_g",
        "length_mm",
        "width_mm",
        "height_mm",
    ),
}

_PACKAGE_SKIP_FIELDS = frozenset({"weight_g", "length_mm", "width_mm", "height_mm"})


def _discriminative_set(specs: Mapping[str, AttrSpec], category: str | None) -> set[str]:
    if category:
        if category in DISCRIMINATIVE_FIELDS:
            return {f for f in DISCRIMINATIVE_FIELDS[category] if f in specs}
        ont_disc = CATEGORIES.get(category, {}).get("discriminative_fields")
        if ont_disc:
            return {f for f in ont_disc if f in specs}
    # Infer from specs if category not supplied
    if "max_torque_hard_nm" in specs or "voltage_v" in specs:
        return {f for f in DISCRIMINATIVE_FIELDS["tools/power_tools"] if f in specs}
    if "display_in" in specs or "battery_mah" in specs:
        return {f for f in DISCRIMINATIVE_FIELDS["electronics/smartphones"] if f in specs}
    return {f for f in DISCRIMINATIVE_FIELDS["generic"] if f in specs}


def _ctx_rank(field: str, ctx: str | None) -> int:
    prio = CANONICAL_CONTEXT_PRIORITY.get(field)
    if not prio:
        return 0
    if ctx in prio:
        return prio.index(ctx)
    if ctx is None:
        return len(prio)
    return len(prio) + 1


def _trace_log(trace: Any, msg: str) -> None:
    if trace is None:
        return
    if hasattr(trace, "log") and callable(trace.log):
        trace.log(msg)
    elif hasattr(trace, "append") and callable(trace.append):
        trace.append(msg)


def extract_page_fingerprint(
    page: Page,
    specs: dict[str, AttrSpec],
    syn: list[tuple[str, AttrSpec]],
    structured: dict[str, Any] | None = None,
    *,
    category: str | None = None,
) -> dict[str, Any]:
    """Extract canonical discriminative spec values from a single page."""
    if structured is None:
        if page.raw_json is not None:
            structured = extract_structured_json(page.raw_json)
        else:
            structured = extract_structured(page.html)

    allowed = _discriminative_set(specs, category)
    raw_pairs: list[tuple[str, str, str, str | None]] = []
    st_ext = structured.get("extractor") or "jsonld"
    for k, v in (structured.get("raw_fields") or {}).items():
        for k2, v2, span2, ctx2 in expand_kv_pair(k, v, f"{k}: {v}"):
            raw_pairs.append((k2, v2, span2, ctx2))
    skip_kv = (
        page.raw_json is not None
        and st_ext in ("wikidata_json", "icecat_json", "barcode_json")
        and bool(structured.get("raw_fields"))
    )
    if not skip_kv:
        for k, v, span in extract_kv(page.text):
            for k2, v2, span2, ctx2 in expand_kv_pair(k, v, span):
                raw_pairs.append((k2, v2, span2, ctx2))

    # field -> (rank, value)
    best: dict[str, tuple[int, Any]] = {}
    for key, raw, span, explicit_ctx in raw_pairs:
        spec = specs.get(key) or map_key(key, syn)
        if spec is None or spec.key not in allowed:
            continue
        nv = normalize_value(raw, spec)
        if nv is None:
            continue
        value, _unit = nv
        if not in_range(spec, value):
            continue
        if not grounded(raw, span):
            continue
        ctx = explicit_ctx if explicit_ctx is not None else detect_context(f"{key} {raw}")
        if ctx == "package" and spec.key in _PACKAGE_SKIP_FIELDS:
            continue
        rank = _ctx_rank(spec.key, ctx)
        prev = best.get(spec.key)
        if prev is None or rank < prev[0]:
            best[spec.key] = (rank, value)

    return {k: v for k, (_, v) in best.items()}


def build_negative_evidence(
    sibling_pages: Sequence[Page],
    specs: dict[str, AttrSpec],
    syn: list[tuple[str, AttrSpec]],
    structured_fn: Callable[[Page], dict[str, Any]] | None = None,
    *,
    category: str | None = None,
) -> dict[str, list[Any]]:
    """Aggregate discriminative spec values seen on confirmed sibling/wrong-model pages."""
    neg: dict[str, list[Any]] = {}
    for page in sibling_pages:
        st = structured_fn(page) if structured_fn is not None else None
        fp = extract_page_fingerprint(page, specs, syn, structured=st, category=category)
        for field, val in fp.items():
            spec = specs.get(field)
            if spec is None:
                continue
            bucket = neg.setdefault(field, [])
            if not any(equivalent(existing, val, spec) for existing in bucket):
                bucket.append(val)
    return neg


def apply_negative_evidence(
    claims: list[Claim],
    neg_evidence: Mapping[str, Sequence[Any]],
    specs: dict[str, AttrSpec],
    trace: Any = None,
    *,
    category: str | None = None,
    penalty: float = 0.4,
    drop_below: float = 0.5,
    penalized_urls_out: set[str] | None = None,
) -> list[Claim]:
    """Penalize or drop non-anchored pages whose specs strongly match sibling negative evidence."""
    if not claims or not neg_evidence:
        return list(claims)

    allowed = _discriminative_set(specs, category)
    by_field_all: dict[str, list[Claim]] = defaultdict(list)
    for c in claims:
        by_field_all[c.field].append(c)

    # Anchor profile from Tier A or exact-matched pages (entity_match >= 0.99), excluding secondary contexts.
    anchor_by_field: dict[str, list[Claim]] = defaultdict(list)
    for c in claims:
        if c.field not in allowed:
            continue
        if c.tier == "A" or c.entity_match >= 0.99:
            anchor_by_field[c.field].append(c)

    anchor_profile: dict[str, list[Any]] = {}
    for fld, a_claims in anchor_by_field.items():
        spec = specs.get(fld)
        if spec is None:
            continue
        canon_ctx = active_canonical_context(spec, a_claims)
        for c in a_claims:
            if is_secondary_context_claim(c, canon_ctx):
                continue
            bucket = anchor_profile.setdefault(fld, [])
            if not any(equivalent(ev, c.value, spec) for ev in bucket):
                bucket.append(c.value)

    # Subtract values already belonging to the target anchor profile.
    effective_neg: dict[str, list[Any]] = {}
    for fld, vals in neg_evidence.items():
        if fld not in allowed:
            continue
        spec = specs.get(fld)
        if spec is None:
            continue
        target_vals = anchor_profile.get(fld, [])
        filtered = [v for v in vals if not any(equivalent(tv, v, spec) for tv in target_vals)]
        if filtered:
            effective_neg[fld] = filtered

    if len(effective_neg) < 2:
        return list(claims)

    by_url: dict[str, list[Claim]] = defaultdict(list)
    for c in claims:
        by_url[c.url].append(c)

    out: list[Claim] = []
    for url, u_claims in by_url.items():
        # Never penalize anchored pages.
        if any(c.tier == "A" or c.entity_match >= 0.99 for c in u_claims):
            out.extend(u_claims)
            continue

        compared = 0
        matches_sibling = 0
        contradicts_target = 0

        u_by_field: dict[str, list[Claim]] = defaultdict(list)
        for c in u_claims:
            if c.field in effective_neg:
                u_by_field[c.field].append(c)

        for fld, f_claims in u_by_field.items():
            spec = specs.get(fld)
            if spec is None:
                continue
            canon_ctx = active_canonical_context(spec, f_claims)
            primary = [c for c in f_claims if not is_secondary_context_claim(c, canon_ctx)]
            if not primary:
                continue
            neg_vals = effective_neg[fld]
            target_vals = anchor_profile.get(fld, [])
            compared += 1
            if any(equivalent(c.value, nv, spec) for c in primary for nv in neg_vals):
                matches_sibling += 1
            if target_vals and not any(equivalent(c.value, tv, spec) for c in primary for tv in target_vals):
                contradicts_target += 1

        if compared >= 2 and matches_sibling >= 2 and contradicts_target >= 2 and (matches_sibling / compared) >= 0.8:
            if penalized_urls_out is not None:
                penalized_urls_out.add(url)
            domain = u_claims[0].domain
            old_em = u_claims[0].entity_match
            new_em = round(old_em * penalty, 3)
            action = "dropped" if new_em < drop_below else f"entity_match {old_em}->{new_em}"
            _trace_log(
                trace,
                f"negative_evidence: {domain} matches_sibling={matches_sibling}/{compared} "
                f"contradicts_target={contradicts_target} -> {action}",
            )
            if new_em < drop_below:
                continue
            for c in u_claims:
                out.append(c.model_copy(update={"entity_match": new_em}))
        else:
            out.extend(u_claims)

    return out
