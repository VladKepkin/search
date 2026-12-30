"""Guard: hard constraints, grounding re-check, variant leakage, cross-field invariants."""
from __future__ import annotations

import math
import re
import statistics
from collections import defaultdict
from typing import Any

from .gtin import gtin_checksum_ok
from .models import Candidate, Claim, Resolution, ResolvedField
from .normalize import nfkc
from .ontology import AttrSpec


def in_range(spec: AttrSpec, value) -> bool:
    if spec.kind != "number" or spec.range is None:
        return True
    try:
        return spec.range[0] <= float(value) <= spec.range[1]
    except (TypeError, ValueError):
        return False


_LETTER = r"[^\W\d_]"


def _in_span_literal(token: str, span: str) -> bool:
    """Match token inside span without matching inside a larger number or word."""
    esc = re.escape(token)
    left = r"(?<![\d.,])" if token[0].isdigit() else (rf"(?<!{_LETTER})" if token[0].isalpha() else "")
    right = r"(?![\d.,])" if token[-1].isdigit() else (rf"(?!{_LETTER})" if token[-1].isalpha() else "")
    return bool(re.search(left + esc + right, span))


def _num_in_span(num: str, span: str) -> bool:
    """Match a number token with strict numeric boundaries."""
    esc = re.escape(num)
    return bool(re.search(rf"(?<![\d.,]){esc}(?![\d]|[.,]\d)", span))


def _unit_in_span(unit: str, span: str) -> bool:
    """Match a unit token with letter boundaries, handling min-1 and inch quotes."""
    if unit in ('"', "″"):
        return bool(re.search(r'["″]', span))
    if re.fullmatch(r"min[\-−]1", unit):
        return bool(re.search(rf"(?<!{_LETTER})min[\-−]1(?!\d)", span))
    esc = re.escape(unit)
    left = rf"(?<!{_LETTER})" if unit[0].isalpha() else ""
    right = rf"(?!{_LETTER})" if unit[-1].isalpha() else ""
    return bool(re.search(left + esc + right, span))


def grounded(raw: str, span: str) -> bool:
    """The raw string must literally occur in the evidence span (after unicode normalization and whitespace folding)."""
    r = re.sub(r"\s+", " ", nfkc(raw)).strip().lower()
    s = re.sub(r"\s+", " ", nfkc(span)).strip().lower()
    if not r:
        return False
    if _in_span_literal(r, s):
        return True
    # split values ("35 / 20 Nm" -> "35 Nm"): every number token and unit token must occur in the span
    r_no_min = re.sub(r"min[\-−]1", " ", r)
    nums = re.findall(r"\d+(?:[.,]\d+)?", r_no_min)
    units = re.findall(r"min[\-−]1|n\.m|[^\W\d_]+(?:[·/][^\W\d_]+)*|[\"″]", r)
    return bool(nums) and all(_num_in_span(n, s) for n in nums) and all(_unit_in_span(u, s) for u in units)


def evidence_grounded(evidence: str, page_text: str) -> bool:
    """Strict contiguous grounding check: evidence quote must appear verbatim inside page_text."""
    e = re.sub(r"\s+", " ", nfkc(evidence)).strip().lower()
    t = re.sub(r"\s+", " ", nfkc(page_text)).strip().lower()
    if not e:
        return False
    return _in_span_literal(e, t)


def prefilter_claims(claims: list[Claim], specs: dict[str, AttrSpec], trace: list[str]) -> list[Claim]:
    out = []
    for c in claims:
        spec = specs.get(c.field)
        if spec is None:
            out.append(c)
            continue
        if not in_range(spec, c.value):
            trace.append(f"reject {c.field}={c.value} from {c.domain}: out of range {spec.range}")
            continue
        if not grounded(c.raw, c.span):
            trace.append(f"reject {c.field}={c.raw!r} from {c.domain}: not grounded in span")
            continue
        out.append(c)
    return out


def check_identity(identity: dict, trace: list[str]) -> list[str]:
    warnings = []
    gt = identity.get("gtins")
    if isinstance(gt, ResolvedField) and gt.value:
        bad = [g for g in gt.value if not gtin_checksum_ok(g)]
        if bad:
            warnings.append(f"invalid GTIN checksum: {bad}")
    return warnings


def _mark_constraint(rf: ResolvedField, name: str) -> None:
    if rf.resolution is None:
        rf.resolution = Resolution(method="none", constraints_checked=[name])
    elif name not in rf.resolution.constraints_checked:
        rf.resolution.constraints_checked.append(name)


def _num(rf: ResolvedField | None) -> float | None:
    if rf is None or rf.value is None or isinstance(rf.value, bool):
        return None
    if rf.status not in ("verified", "single_source", "inferred"):
        return None
    try:
        return float(rf.value)
    except (TypeError, ValueError):
        return None


def _downgrade_to_conflict(
    rf: ResolvedField,
    reason: str,
    *,
    counter_value: Any,
    counter_unit: str | None,
    counter_sources: list[str],
) -> None:
    cands = list(rf.candidates)
    cur_val = rf.value
    cur_sources = [s.url for s in rf.sources]
    if cur_val is not None and not any(c.value == cur_val for c in cands):
        cands.insert(
            0,
            Candidate(
                value=cur_val,
                unit=rf.unit,
                score=round(rf.confidence, 3),
                sources=cur_sources,
                rejected_reason=reason,
            ),
        )
    if len(cands) < 2:
        cands.append(
            Candidate(
                value=counter_value,
                unit=counter_unit,
                score=0.0,
                sources=list(counter_sources),
                rejected_reason=reason,
            )
        )
    rf.status = "conflict"
    rf.value = None
    rf.raw = []
    rf.sources = []
    rf.candidates = cands
    rf.confidence = round(min(rf.confidence, 0.4), 3)


def cross_field(
    fields: dict[str, ResolvedField],
    trace: list[str],
    *,
    claims: list[Claim] | None = None,
) -> list[str]:
    """Cross-field invariants covering torque, memory, display/body, weight context, battery, and dimensions."""
    w: list[str] = []

    # 1) torque_soft_le_hard
    h_rf, s_rf = fields.get("max_torque_hard_nm"), fields.get("max_torque_soft_nm")
    hv, sv = _num(h_rf), _num(s_rf)
    if hv is not None and sv is not None and h_rf is not None and s_rf is not None:
        if sv > hv:
            msg = "invariant violated: torque_soft_le_hard (soft torque > hard torque); both downgraded to conflict"
            w.append(msg)
            trace.append(msg)
            h_src = [s.url for s in h_rf.sources]
            s_src = [s.url for s in s_rf.sources]
            _downgrade_to_conflict(h_rf, "torque_soft_le_hard", counter_value=sv, counter_unit=s_rf.unit, counter_sources=s_src)
            _downgrade_to_conflict(s_rf, "torque_soft_le_hard", counter_value=hv, counter_unit=h_rf.unit, counter_sources=h_src)
        else:
            _mark_constraint(h_rf, "torque_soft_le_hard")
            _mark_constraint(s_rf, "torque_soft_le_hard")

    # 2) ram_le_storage
    r_rf, st_rf = fields.get("ram_gb"), fields.get("storage_gb")
    rv, stv = _num(r_rf), _num(st_rf)
    if rv is not None and stv is not None and r_rf is not None and st_rf is not None:
        if rv > stv:
            msg = "invariant violated: ram_le_storage (RAM > storage); both downgraded to conflict"
            w.append(msg)
            trace.append(msg)
            r_src = [s.url for s in r_rf.sources]
            st_src = [s.url for s in st_rf.sources]
            _downgrade_to_conflict(r_rf, "ram_le_storage", counter_value=stv, counter_unit=st_rf.unit, counter_sources=st_src)
            _downgrade_to_conflict(st_rf, "ram_le_storage", counter_value=rv, counter_unit=r_rf.unit, counter_sources=r_src)
        else:
            _mark_constraint(r_rf, "ram_le_storage")
            _mark_constraint(st_rf, "ram_le_storage")

    # 3) display_fits_body
    d_rf = fields.get("display_in")
    len_rf, wid_rf, hgt_rf = fields.get("length_mm"), fields.get("width_mm"), fields.get("height_mm")
    dv = _num(d_rf)
    lv, wv, hgtv = _num(len_rf), _num(wid_rf), _num(hgt_rf)
    if dv is not None and dv > 0 and d_rf is not None and lv is not None and lv > 0 and wv is not None and wv > 0:
        dims = [lv, wv]
        dim_rfs = [len_rf, wid_rf]
        if hgtv is not None and hgtv > 0 and hgt_rf is not None:
            dims.append(hgtv)
            dim_rfs.append(hgt_rf)
        d1, d2 = sorted(dims, reverse=True)[:2]
        body_diag_mm = math.hypot(d1, d2)
        screen_mm = dv * 25.4
        if screen_mm > body_diag_mm * 1.05:
            msg = (
                f"invariant violated: display_fits_body (display {dv} in = {screen_mm:.1f} mm "
                f"> body diagonal {body_diag_mm:.1f} mm); display_in downgraded to conflict"
            )
            w.append(msg)
            trace.append(msg)
            dim_sources: list[str] = []
            for drf in dim_rfs:
                if drf is not None:
                    dim_sources.extend(s.url for s in drf.sources)
            _downgrade_to_conflict(
                d_rf,
                "display_fits_body",
                counter_value=round(body_diag_mm / 25.4, 2),
                counter_unit="in",
                counter_sources=dim_sources,
            )
        else:
            _mark_constraint(d_rf, "display_fits_body")
            for drf in dim_rfs:
                if drf is not None:
                    _mark_constraint(drf, "display_fits_body")

    # 4) weight_context_order (warning only, no downgrade)
    if claims is not None:
        ctx_order = ("net_without_battery", "with_battery", "package")
        by_ctx: dict[str, list[float]] = defaultdict(list)
        for c in claims:
            if c.field != "weight_g" or c.context not in ctx_order or isinstance(c.value, bool):
                continue
            try:
                val = float(c.value)
            except (TypeError, ValueError):
                continue
            if val > 0:
                by_ctx[c.context].append(val)
        if len(by_ctx) >= 2:
            med = {k: statistics.median(v) for k, v in by_ctx.items()}
            violations: list[str] = []
            if "net_without_battery" in med and "with_battery" in med:
                if med["net_without_battery"] > med["with_battery"] * 1.03:
                    violations.append(
                        f"net_without_battery ({med['net_without_battery']:.1f}g) > with_battery ({med['with_battery']:.1f}g)"
                    )
            if "with_battery" in med and "package" in med:
                if med["with_battery"] > med["package"] * 1.03:
                    violations.append(
                        f"with_battery ({med['with_battery']:.1f}g) > package ({med['package']:.1f}g)"
                    )
            if "net_without_battery" in med and "package" in med:
                if med["net_without_battery"] > med["package"] * 1.03:
                    violations.append(
                        f"net_without_battery ({med['net_without_battery']:.1f}g) > package ({med['package']:.1f}g)"
                    )
            if violations:
                msg = f"invariant violated: weight_context_order ({'; '.join(violations)})"
                w.append(msg)
                trace.append(msg)
            else:
                wt_rf = fields.get("weight_g")
                if wt_rf is not None:
                    _mark_constraint(wt_rf, "weight_context_order")

    # 5) battery_ah_mah_consistency
    ah_rf, mah_rf = fields.get("battery_capacity_ah"), fields.get("battery_mah")
    ahv, mahv = _num(ah_rf), _num(mah_rf)
    if ahv is not None and ahv > 0 and mahv is not None and mahv > 0 and ah_rf is not None and mah_rf is not None:
        ah_as_mah = ahv * 1000.0
        rel_diff = abs(ah_as_mah - mahv) / max(ah_as_mah, mahv)
        if rel_diff > 0.05:
            msg = (
                f"invariant violated: battery_ah_mah_consistency ({ahv} Ah = {ah_as_mah:.0f} mAh vs {mahv:.0f} mAh); "
                "both downgraded to conflict"
            )
            w.append(msg)
            trace.append(msg)
            ah_src = [s.url for s in ah_rf.sources]
            mah_src = [s.url for s in mah_rf.sources]
            _downgrade_to_conflict(
                ah_rf,
                "battery_ah_mah_consistency",
                counter_value=round(mahv / 1000.0, 3),
                counter_unit=ah_rf.unit,
                counter_sources=mah_src,
            )
            _downgrade_to_conflict(
                mah_rf,
                "battery_ah_mah_consistency",
                counter_value=round(ah_as_mah, 1),
                counter_unit=mah_rf.unit,
                counter_sources=ah_src,
            )
        else:
            _mark_constraint(ah_rf, "battery_ah_mah_consistency")
            _mark_constraint(mah_rf, "battery_ah_mah_consistency")

    # 6) dimensions_positive_ratio (warning only, no downgrade)
    if (
        lv is not None and lv > 0 and len_rf is not None
        and wv is not None and wv > 0 and wid_rf is not None
        and hgtv is not None and hgtv > 0 and hgt_rf is not None
    ):
        ratio = max(lv, wv, hgtv) / min(lv, wv, hgtv)
        if ratio > 500.0:
            msg = (
                f"invariant violated: dimensions_positive_ratio "
                f"(ratio {ratio:.1f} > 500 for {lv}x{wv}x{hgtv} mm)"
            )
            w.append(msg)
            trace.append(msg)
        else:
            _mark_constraint(len_rf, "dimensions_positive_ratio")
            _mark_constraint(wid_rf, "dimensions_positive_ratio")
            _mark_constraint(hgt_rf, "dimensions_positive_ratio")

    return w
