"""Evaluation harness: runs PTE on golden items and computes the acceptance metrics from docs/01.

Usage: python eval/run_eval.py [--golden eval/golden.jsonl] [--live] [--baseline eval/baselines/out/perplexity.jsonl]
       [--calibration cal.json] [--fit-calibration cal_out.json] [--report-json report.json]
Offline by default (fixtures). --live adds real connectors (needs network and, optionally, API keys).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pte.connectors import ConnectorRegistry, FixtureConnector, build_live_connectors  # noqa: E402
from pte.fetch import Fetcher  # noqa: E402
from pte.guard import grounded  # noqa: E402
from pte.normalize import canonical_string  # noqa: E402
from pte.pipeline import Pipeline  # noqa: E402
from pte.policy import DomainPolicy  # noqa: E402
from pte.query import detect_brand  # noqa: E402
from pte.serialize import to_document  # noqa: E402

try:
    from pte.calibration import compute_ece as _pte_compute_ece  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - safe fallback during parallel wave
    _pte_compute_ece = None


def _fallback_compute_ece(pairs: list[tuple[float, int]], bins: int = 10) -> dict[str, float]:
    """Fallback ECE, MCE, and Brier score when pte.calibration is unavailable."""
    if not pairs:
        return {"ece": 0.0, "mce": 0.0, "brier": 0.0, "n": 0}
    n = len(pairs)
    brier = sum((max(0.0, min(1.0, float(p))) - int(y)) ** 2 for p, y in pairs) / n
    ece = 0.0
    mce = 0.0
    for i in range(bins):
        lo = i / bins
        hi = (i + 1) / bins
        bucket = [
            (max(0.0, min(1.0, float(p))), int(y))
            for p, y in pairs
            if (lo <= p < hi) or (i == bins - 1 and p == hi)
        ]
        if not bucket:
            continue
        avg_conf = sum(p for p, _ in bucket) / len(bucket)
        avg_acc = sum(y for _, y in bucket) / len(bucket)
        gap = abs(avg_conf - avg_acc)
        ece += (len(bucket) / n) * gap
        if gap > mce:
            mce = gap
    return {"ece": round(ece, 6), "mce": round(mce, 6), "brier": round(brier, 6), "n": n}


def compute_calibration_metrics(pairs: list[tuple[float, int]], bins: int = 10) -> dict[str, float]:
    if _pte_compute_ece is not None:
        confs = [float(p) for p, _ in pairs]
        outs = [int(y) for _, y in pairs]
        res = _pte_compute_ece(confs, outs, n_bins=bins)
        return {
            "ece": round(float(res.ece), 6),
            "mce": round(float(res.mce), 6),
            "brier": round(float(res.brier_score), 6),
            "n": int(res.n_samples),
        }
    return _fallback_compute_ece(pairs, bins=bins)


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _logit(p: float) -> float:
    p = max(1e-6, min(1.0 - 1e-6, float(p)))
    return math.log(p / (1.0 - p))


def _fit_temperature(pairs: list[tuple[float, int]]) -> dict:
    """Grid-search temperature scaling on log-loss for safe offline calibration fitting."""
    if not pairs:
        return {"method": "temperature", "temperature": 1.0, "n": 0}
    best_t, best_loss = 1.0, float("inf")
    for step in range(25, 401, 5):
        t = step / 100.0
        loss = 0.0
        for p, y in pairs:
            q = _sigmoid(_logit(p) / t)
            q = max(1e-7, min(1.0 - 1e-7, q))
            loss -= y * math.log(q) + (1 - y) * math.log(1.0 - q)
        if loss < best_loss:
            best_loss = loss
            best_t = t
    return {"method": "temperature", "temperature": round(best_t, 4), "n": len(pairs)}


def _apply_calibration(p: float, cal: dict | None) -> float:
    if not cal:
        return max(0.0, min(1.0, float(p)))
    if cal.get("method") == "temperature":
        t = float(cal.get("temperature", 1.0)) or 1.0
        return max(0.0, min(1.0, _sigmoid(_logit(p) / t)))
    return max(0.0, min(1.0, float(p)))


def same(a, b) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= 0.03 * max(abs(float(a)), abs(float(b)), 1e-9)
    if isinstance(a, list) and isinstance(b, list):
        return sorted(map(str, a)) == sorted(map(str, b))
    return canonical_string(str(a)) == canonical_string(str(b))


def get_field(doc: dict, path: str) -> dict | None:
    sec, key = path.split(".", 1)
    return doc.get(sec, {}).get(key)


def score_doc(doc: dict, item: dict, cal: dict | None = None) -> tuple[dict, list[tuple[float, int]]]:
    exp = item["expected"]
    m = {"entity_ok": 0, "fields_expected": 0, "covered": 0, "verified_total": 0, "verified_correct": 0, "single_total": 0, "single_correct": 0,
         "fabricated": 0, "values_total": 0, "forbidden_hits": 0, "status_expected": 0, "status_ok": 0}
    pairs: list[tuple[float, int]] = []
    idn = doc["identity"]
    e_id = exp.get("identity", {})
    m["entity_ok"] = int(all(same(idn.get(k, {}).get("value"), v) for k, v in e_id.items()))
    for path, truth in exp.get("fields", {}).items():
        m["fields_expected"] += 1
        f = get_field(doc, path)
        if not f or f.get("value") is None:
            continue
        m["covered"] += 1
        ok = int(same(f["value"], truth))
        conf = f.get("confidence")
        if isinstance(conf, (int, float)):
            pairs.append((_apply_calibration(float(conf), cal), ok))
        if f["status"] == "verified":
            m["verified_total"] += 1
            m["verified_correct"] += ok
        elif f["status"] == "single_source":
            m["single_total"] += 1
            m["single_correct"] += ok
    for sec in ("core", "attributes"):
        for key, f in doc.get(sec, {}).items():
            if f.get("value") is None:
                continue
            m["values_total"] += 1
            if not any(grounded(r, s.get("snippet", "")) for r in f.get("raw", []) for s in f.get("sources", [])):
                m["fabricated"] += 1
            for bad in exp.get("forbidden", {}).get(f"{sec}.{key}", []):
                if same(f["value"], bad):
                    m["forbidden_hits"] += 1
    for path, st in exp.get("expected_status", {}).items():
        m["status_expected"] += 1
        f = get_field(doc, path)
        m["status_ok"] += int(bool(f) and f.get("status") == st)
    return m, pairs


def score_baseline(doc: dict, item: dict) -> dict:
    """Baseline docs are flat {path: value}; no statuses, no provenance -> every value counts as an assertion."""
    exp = item["expected"]
    m = {"fields_expected": 0, "covered": 0, "correct": 0, "forbidden_hits": 0, "entity_ok": 0}
    m["entity_ok"] = int(all(same(doc.get(f"identity.{k}"), v) for k, v in exp.get("identity", {}).items()))
    for path, truth in exp.get("fields", {}).items():
        m["fields_expected"] += 1
        v = doc.get(path)
        if v is None:
            continue
        m["covered"] += 1
        m["correct"] += same(v, truth)
    for path, bads in exp.get("forbidden", {}).items():
        v = doc.get(path)
        if v is not None and any(same(v, b) for b in bads):
            m["forbidden_hits"] += 1
    return m


async def run_item(item: dict, live: bool, cache: Path) -> dict:
    connectors, fallbacks, local, fx_tiers = [], [], {}, {}
    if item.get("fixtures"):
        fx = FixtureConnector(ROOT / item["fixtures"])
        connectors.append(fx)
        local = fx.local_map()
        fx_tiers = fx.domain_tiers()
    if live:
        tier_a = [d for d, t in {**fx_tiers, **item.get("tiers", {})}.items() if t == "A"]
        primary, fallbacks = build_live_connectors(
            brand=detect_brand(item["name"]),
            tier_a=tier_a,
        )
        connectors.extend(primary)
    policy = DomainPolicy.default().with_overrides(
        tiers={**fx_tiers, **item.get("tiers", {})},
        owners=item.get("owners"),
    )
    fetcher = Fetcher(cache, offline=not live, local_map=local)
    async with fetcher:
        out = await Pipeline(
            ConnectorRegistry(connectors, fallback_connectors=fallbacks),
            fetcher,
            policy=policy,
        ).run(item["name"], hints=item.get("hints"))
    return to_document(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", default=str(ROOT / "eval/golden.jsonl"))
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--baseline", help="jsonl of {id, fields:{path:value}} from eval/baselines/*.py")
    ap.add_argument("--cache", default=str(ROOT / ".pte_cache"))
    ap.add_argument("--out", default=str(ROOT / "eval/out"))
    ap.add_argument("--calibration", help="path to calibration JSON file to apply to confidence scores")
    ap.add_argument("--fit-calibration", help="path to save fitted calibration JSON from evaluated pairs")
    ap.add_argument("--report-json", help="path to write structured JSON evaluation report")
    args = ap.parse_args()

    cal_data = None
    if args.calibration:
        cal_path = Path(args.calibration)
        if cal_path.exists():
            cal_data = json.loads(cal_path.read_text(encoding="utf-8"))

    items = [json.loads(l) for l in Path(args.golden).read_text(encoding="utf-8").splitlines() if l.strip()]
    base = {}
    if args.baseline and Path(args.baseline).exists():
        base = {json.loads(l)["id"]: json.loads(l)["fields"] for l in Path(args.baseline).read_text(encoding="utf-8").splitlines() if l.strip()}
    Path(args.out).mkdir(parents=True, exist_ok=True)
    tot: dict[str, int] = {}
    btot: dict[str, int] = {}
    cal_pairs: list[tuple[float, int]] = []
    per_item: list[dict] = []
    for it in items:
        doc = asyncio.run(run_item(it, args.live, Path(args.cache)))
        (Path(args.out) / f"{it['id']}.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
        m, pairs = score_doc(doc, it, cal=cal_data)
        cal_pairs.extend(pairs)
        for k, v in m.items():
            tot[k] = tot.get(k, 0) + v
        item_ok = (m["fabricated"] == 0 and m["forbidden_hits"] == 0 and m["verified_correct"] == m["verified_total"]
                   and m["entity_ok"] == 1 and m["status_ok"] == m["status_expected"])
        per_item.append({"id": it["id"], "ok": item_ok, "metrics": m})
        if it["id"] in base:
            for k, v in score_baseline(base[it["id"]], it).items():
                btot[k] = btot.get(k, 0) + v

    if args.fit_calibration:
        fit_path = Path(args.fit_calibration)
        fit_path.parent.mkdir(parents=True, exist_ok=True)
        fit_obj = _fit_temperature(cal_pairs)
        fit_path.write_text(json.dumps(fit_obj, indent=2), encoding="utf-8")

    cal_metrics = compute_calibration_metrics(cal_pairs)
    n = len(items)

    def pct(a, b):
        return f"{100 * a / b:.1f}%" if b else "n/a"

    print(f"items: {n}")
    print(f"AC-C1 entity accuracy:           {pct(tot['entity_ok'], n)}")
    print(f"AC-C2 precision@verified:        {pct(tot['verified_correct'], tot['verified_total'])}  ({tot['verified_correct']}/{tot['verified_total']})")
    print(f"AC-C3 precision@single_source:   {pct(tot['single_correct'], tot['single_total'])}  ({tot['single_correct']}/{tot['single_total']})")
    print(f"AC-C4 fabrication rate:          {pct(tot['fabricated'], tot['values_total'])}  ({tot['fabricated']}/{tot['values_total']})")
    print(f"AC-C6 ECE / Brier score:         {cal_metrics['ece']:.4f} / {cal_metrics['brier']:.4f}  (MCE={cal_metrics['mce']:.4f}, n={cal_metrics['n']})")
    print(f"AC-C7 variant/sibling leakage:   {tot['forbidden_hits']} forbidden values emitted")
    print(f"AC-C5 expected statuses:         {pct(tot['status_ok'], tot['status_expected'])}")
    print(f"AC-R  coverage of golden fields: {pct(tot['covered'], tot['fields_expected'])}")
    if btot:
        print("--- baseline (same golden, flat answers, no provenance) ---")
        print(f"entity accuracy: {pct(btot['entity_ok'], n)} | precision: {pct(btot['correct'], btot['covered'])} | coverage: {pct(btot['covered'], btot['fields_expected'])} | forbidden hits: {btot['forbidden_hits']}")
    blocking = tot["fabricated"] == 0 and tot["forbidden_hits"] == 0 and tot["verified_correct"] == tot["verified_total"]
    print("BLOCKING ACs:", "PASS" if blocking else "FAIL")

    if args.report_json:
        report_path = Path(args.report_json)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "golden": str(args.golden),
            "items": n,
            "totals": tot,
            "calibration": cal_metrics,
            "baseline": btot or None,
            "blocking_pass": blocking,
            "per_item": per_item,
        }
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    return 0 if blocking else 1


if __name__ == "__main__":
    sys.exit(main())
