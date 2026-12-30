"""Batch resolution runner, file readers, checkpoint/resume, and enriched exporters."""
from __future__ import annotations

import asyncio
import csv
import hashlib
import io
import json
import logging
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "query": ("query", "name", "title", "product", "product_name", "назва", "товар"),
    "mpn": ("mpn", "sku", "part_number", "артикул"),
    "gtin": ("gtin", "ean", "ean13", "upc", "barcode", "штрихкод"),
    "brand": ("brand", "manufacturer", "бренд", "виробник"),
    "category": ("category", "категорія"),
    "mode": ("mode", "режим"),
}

_FORMULA_PREFIXES = ("=", "+", "@")


def _clean_str(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, float) and value.is_integer():
        text = str(int(value))
    else:
        text = str(value).strip()
    return text or None


def _safe_excel_cell(value: Any) -> Any:
    """Protect text cells from Excel formula injection."""
    if isinstance(value, str) and value.startswith(_FORMULA_PREFIXES):
        return "'" + value
    return value


def _safe_csv_cell(value: Any) -> Any:
    if isinstance(value, str) and value.startswith(_FORMULA_PREFIXES):
        return "'" + value
    return value


def _normalize_row_keys(raw: Mapping[Any, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in raw.items():
        if k is None:
            continue
        key = str(k).strip()
        if not key:
            continue
        out[key] = v
    return out


def _pick_alias(lower_map: Mapping[str, Any], field_name: str) -> str | None:
    for alias in _COLUMN_ALIASES[field_name]:
        if alias in lower_map:
            val = _clean_str(lower_map[alias])
            if val is not None:
                return val
    return None


@dataclass
class BatchItem:
    row_index: int
    query: str
    sku: str | None = None
    mpn: str | None = None
    gtin: str | None = None
    brand: str | None = None
    category: str | None = None
    mode: str | None = None
    raw_row: dict[str, Any] = field(default_factory=dict)

    def fingerprint(self, default_mode: str = "standard", default_category: str | None = None) -> str:
        payload = {
            "query": self.query.strip().lower(),
            "sku": (self.sku or "").strip().lower(),
            "mpn": (self.mpn or "").strip().lower(),
            "gtin": (self.gtin or "").strip().lower(),
            "brand": (self.brand or "").strip().lower(),
            "category": (self.category or default_category or "").strip().lower(),
            "mode": (self.mode or default_mode or "standard").strip().lower(),
        }
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def to_hints(self, default_category: str | None = None) -> dict[str, Any]:
        hints: dict[str, Any] = {}
        cat = self.category or default_category
        if cat:
            hints["category"] = cat
        if self.brand:
            hints["brand"] = self.brand
        if self.mpn:
            hints["mpn"] = self.mpn
        if self.sku:
            hints["sku"] = self.sku
        if self.gtin:
            hints["gtin"] = self.gtin
        return hints

    @classmethod
    def from_mapping(cls, row_index: int, raw: Mapping[Any, Any]) -> BatchItem:
        normalized = _normalize_row_keys(raw)
        lower_map = {k.lower(): v for k, v in normalized.items()}
        query = _pick_alias(lower_map, "query") or ""
        sku = _clean_str(lower_map.get("sku"))
        mpn = _pick_alias(lower_map, "mpn")
        gtin = _pick_alias(lower_map, "gtin")
        brand = _pick_alias(lower_map, "brand")
        category = _pick_alias(lower_map, "category")
        mode = _pick_alias(lower_map, "mode")
        if not query:
            parts = [p for p in (brand, mpn or sku, gtin) if p]
            query = " ".join(parts)
        return cls(
            row_index=row_index,
            query=query,
            sku=sku,
            mpn=mpn,
            gtin=gtin,
            brand=brand,
            category=category,
            mode=mode,
            raw_row=normalized,
        )


@dataclass
class BatchRowResult:
    row_index: int
    fingerprint: str
    query: str
    status: str  # "ok" | "error"
    run_id: str | None = None
    pkg_hit: bool = False
    duration_ms: int = 0
    cost_usd: float = 0.0
    verified_count: int = 0
    conflict_count: int = 0
    unknown_count: int = 0
    error: str | None = None
    doc: dict[str, Any] | None = None
    raw_row: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BatchRowResult:
        return cls(
            row_index=int(data["row_index"]),
            fingerprint=str(data.get("fingerprint", "")),
            query=str(data.get("query", "")),
            status=str(data.get("status", "error")),
            run_id=data.get("run_id"),
            pkg_hit=bool(data.get("pkg_hit", False)),
            duration_ms=int(data.get("duration_ms", 0) or 0),
            cost_usd=float(data.get("cost_usd", 0.0) or 0.0),
            verified_count=int(data.get("verified_count", 0) or 0),
            conflict_count=int(data.get("conflict_count", 0) or 0),
            unknown_count=int(data.get("unknown_count", 0) or 0),
            error=data.get("error"),
            doc=dict(data["doc"]) if isinstance(data.get("doc"), Mapping) else None,
            raw_row=dict(data["raw_row"]) if isinstance(data.get("raw_row"), Mapping) else {},
        )


@dataclass
class BatchConfig:
    mode: str = "standard"
    category: str | None = None
    concurrency: int = 4
    use_pkg: bool = True
    refresh: bool = False
    judge: bool = False
    schema: Any = None
    max_rounds: int | None = None
    checkpoint_path: Path | None = None
    resume: bool = False
    retry_errors_on_resume: bool = True
    row_timeout_sec: float | None = None


@dataclass
class BatchSummary:
    total: int = 0
    ok: int = 0
    errors: int = 0
    pkg_hits: int = 0
    resumed: int = 0
    verified_fields: int = 0
    conflict_fields: int = 0
    unknown_fields: int = 0
    total_duration_ms: int = 0
    total_cost_usd: float = 0.0
    wall_time_ms: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def count_doc_statuses(doc: Mapping[str, Any] | None) -> tuple[int, int, int]:
    """Return (verified_count, conflict_count, unknown_count) from a Product Document."""
    if not doc:
        return (0, 0, 0)
    verified = conflict = unknown = 0
    for section in ("core", "attributes", "extra"):
        block = doc.get(section)
        if not isinstance(block, Mapping):
            continue
        for val in block.values():
            if not isinstance(val, Mapping):
                continue
            st = val.get("status")
            if st == "verified":
                verified += 1
            elif st == "conflict":
                conflict += 1
            elif st == "unknown":
                unknown += 1
    return verified, conflict, unknown


def summarize_batch(results: Sequence[BatchRowResult], *, wall_time_ms: int = 0, resumed: int = 0) -> BatchSummary:
    summary = BatchSummary(total=len(results), resumed=resumed, wall_time_ms=wall_time_ms)
    for r in results:
        if r.status == "ok":
            summary.ok += 1
        else:
            summary.errors += 1
        if r.pkg_hit:
            summary.pkg_hits += 1
        summary.verified_fields += r.verified_count
        summary.conflict_fields += r.conflict_count
        summary.unknown_fields += r.unknown_count
        summary.total_duration_ms += r.duration_ms
        summary.total_cost_usd += r.cost_usd
    summary.total_cost_usd = round(summary.total_cost_usd, 6)
    return summary


# ---------------------------------------------------------------------------
# Readers
# ---------------------------------------------------------------------------

def _read_csv_bytes(data: bytes) -> list[BatchItem]:
    text = data.decode("utf-8-sig")
    reader = csv.DictReader(io.StringIO(text))
    items: list[BatchItem] = []
    for idx, row in enumerate(reader):
        if row is None:
            continue
        items.append(BatchItem.from_mapping(idx, row))
    return items


def _read_jsonl_bytes(data: bytes) -> list[BatchItem]:
    text = data.decode("utf-8-sig")
    items: list[BatchItem] = []
    idx = 0
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on line {line_no}: {exc}") from exc
        if isinstance(obj, str):
            items.append(BatchItem(row_index=idx, query=obj.strip(), raw_row={"query": obj}))
        elif isinstance(obj, Mapping):
            items.append(BatchItem.from_mapping(idx, obj))
        else:
            raise ValueError(f"Line {line_no}: expected JSON object or string, got {type(obj).__name__}")
        idx += 1
    return items


def _read_xlsx_bytes(data: bytes) -> list[BatchItem]:
    try:
        import openpyxl  # type: ignore[import-untyped]
    except ImportError as exc:
        raise RuntimeError("openpyxl is required for .xlsx support: pip install 'pte[batch]'") from exc

    wb = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    try:
        ws = wb.active
        rows = list(ws.iter_rows(values_only=True))
    finally:
        wb.close()

    if not rows:
        return []
    headers = [str(h).strip() if h is not None else "" for h in rows[0]]
    items: list[BatchItem] = []
    for idx, values in enumerate(rows[1:]):
        if values is None or all(v is None or str(v).strip() == "" for v in values):
            continue
        row_map = {headers[i]: values[i] for i in range(min(len(headers), len(values))) if headers[i]}
        items.append(BatchItem.from_mapping(idx, row_map))
    return items


def read_batch_bytes(data: bytes, filename: str) -> list[BatchItem]:
    """Read batch input items from raw bytes based on file extension."""
    suffix = Path(filename).suffix.lower()
    if suffix == ".csv":
        return _read_csv_bytes(data)
    if suffix in (".jsonl", ".ndjson"):
        return _read_jsonl_bytes(data)
    if suffix == ".xlsx":
        return _read_xlsx_bytes(data)
    raise ValueError(f"Unsupported batch file format '{suffix}'. Supported: .csv, .jsonl, .ndjson, .xlsx")


def read_batch_file(path: Path) -> list[BatchItem]:
    """Read batch input items from a CSV, JSONL/NDJSON, or XLSX file."""
    p = Path(path)
    return read_batch_bytes(p.read_bytes(), p.name)


# ---------------------------------------------------------------------------
# Checkpoint & Runner
# ---------------------------------------------------------------------------

def _load_checkpoint(path: Path) -> dict[tuple[int, str], BatchRowResult]:
    loaded: dict[tuple[int, str], BatchRowResult] = {}
    if not path.exists():
        return loaded
    lines = path.read_text(encoding="utf-8").splitlines()
    for i, raw_line in enumerate(lines):
        line = raw_line.strip()
        if not line:
            continue
        try:
            data = json.loads(line)
            res = BatchRowResult.from_dict(data)
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            if i == len(lines) - 1:
                logger.warning("Ignoring truncated last checkpoint line in %s: %s", path, exc)
            else:
                logger.warning("Skipping invalid checkpoint line %d in %s: %s", i + 1, path, exc)
            continue
        loaded[(res.row_index, res.fingerprint)] = res
    return loaded


BatchResolverFn = Callable[[BatchItem, BatchConfig], Awaitable[BatchRowResult]]


class BatchRunner:
    """Runs batch items concurrently with crash-safe JSONL checkpoint/resume."""

    def __init__(self, resolver: BatchResolverFn, config: BatchConfig | None = None) -> None:
        self.resolver = resolver
        self.config = config or BatchConfig()

    async def run(
        self,
        items: Sequence[BatchItem],
        *,
        on_progress: Callable[[int, int, BatchRowResult], Any] | None = None,
    ) -> tuple[list[BatchRowResult], BatchSummary]:
        t0 = time.monotonic()
        cfg = self.config
        total = len(items)
        sem = asyncio.Semaphore(max(1, cfg.concurrency))
        ckpt_lock = asyncio.Lock()
        results_by_idx: dict[int, BatchRowResult] = {}
        resumed_count = 0

        ckpt_map: dict[tuple[int, str], BatchRowResult] = {}
        ckpt_path = Path(cfg.checkpoint_path) if cfg.checkpoint_path else None
        if ckpt_path and cfg.resume:
            ckpt_map = _load_checkpoint(ckpt_path)

        ckpt_fp = None
        if ckpt_path:
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            mode = "a" if (cfg.resume and ckpt_path.exists()) else "w"
            ckpt_fp = ckpt_path.open(mode, encoding="utf-8")

        completed_counter = 0

        async def _write_checkpoint(res: BatchRowResult) -> None:
            if ckpt_fp is None:
                return
            async with ckpt_lock:
                ckpt_fp.write(json.dumps(res.to_dict(), ensure_ascii=False, default=str) + "\n")
                ckpt_fp.flush()

        def _notify(res: BatchRowResult) -> None:
            nonlocal completed_counter
            completed_counter += 1
            if on_progress is not None:
                try:
                    on_progress(completed_counter, total, res)
                except Exception:
                    pass

        async def _process(item: BatchItem) -> None:
            nonlocal resumed_count
            fp = item.fingerprint(default_mode=cfg.mode, default_category=cfg.category)

            if cfg.resume and (item.row_index, fp) in ckpt_map:
                cached = ckpt_map[(item.row_index, fp)]
                if cached.status == "ok" or not cfg.retry_errors_on_resume:
                    results_by_idx[item.row_index] = cached
                    resumed_count += 1
                    _notify(cached)
                    return

            if not item.query.strip():
                res = BatchRowResult(
                    row_index=item.row_index,
                    fingerprint=fp,
                    query="",
                    status="error",
                    error="empty query and no brand/mpn/sku/gtin identifiers provided",
                    raw_row=dict(item.raw_row),
                )
                results_by_idx[item.row_index] = res
                await _write_checkpoint(res)
                _notify(res)
                return

            async with sem:
                row_t0 = time.monotonic()
                try:
                    coro = self.resolver(item, cfg)
                    if cfg.row_timeout_sec is not None and cfg.row_timeout_sec > 0:
                        res = await asyncio.wait_for(coro, timeout=cfg.row_timeout_sec)
                    else:
                        res = await coro
                    if not res.fingerprint:
                        res.fingerprint = fp
                    if not res.raw_row and item.raw_row:
                        res.raw_row = dict(item.raw_row)
                    if res.duration_ms <= 0:
                        res.duration_ms = int((time.monotonic() - row_t0) * 1000)
                except asyncio.TimeoutError:
                    res = BatchRowResult(
                        row_index=item.row_index,
                        fingerprint=fp,
                        query=item.query,
                        status="error",
                        duration_ms=int((time.monotonic() - row_t0) * 1000),
                        error=f"row timed out after {cfg.row_timeout_sec}s",
                        raw_row=dict(item.raw_row),
                    )
                except Exception as exc:
                    res = BatchRowResult(
                        row_index=item.row_index,
                        fingerprint=fp,
                        query=item.query,
                        status="error",
                        duration_ms=int((time.monotonic() - row_t0) * 1000),
                        error=f"{type(exc).__name__}: {exc}",
                        raw_row=dict(item.raw_row),
                    )

            results_by_idx[item.row_index] = res
            await _write_checkpoint(res)
            _notify(res)

        try:
            await asyncio.gather(*(_process(item) for item in items))
        finally:
            if ckpt_fp is not None:
                ckpt_fp.close()

        ordered = [results_by_idx[item.row_index] for item in items]
        wall_ms = int((time.monotonic() - t0) * 1000)
        summary = summarize_batch(ordered, wall_time_ms=wall_ms, resumed=resumed_count)
        return ordered, summary


# ---------------------------------------------------------------------------
# Exporters & Conflict Report
# ---------------------------------------------------------------------------

def _flatten_enriched_rows(results: Sequence[BatchRowResult]) -> tuple[list[str], list[dict[str, Any]]]:
    fixed_cols = [
        "row_index",
        "query",
        "status",
        "run_id",
        "pkg_hit",
        "identity_status",
        "identity_confidence",
        "canonical_name",
        "brand",
        "model",
        "mpn",
        "gtins",
        "category_path",
        "verified_count",
        "conflict_count",
        "unknown_count",
        "duration_ms",
        "cost_usd",
        "error",
    ]
    dynamic_cols: list[str] = []
    seen_dyn: set[str] = set()
    rows: list[dict[str, Any]] = []

    for r in results:
        doc = r.doc or {}
        idn = doc.get("identity") if isinstance(doc.get("identity"), Mapping) else {}
        row: dict[str, Any] = {
            "row_index": r.row_index,
            "query": r.query,
            "status": r.status,
            "run_id": r.run_id or "",
            "pkg_hit": r.pkg_hit,
            "identity_status": idn.get("status", ""),
            "identity_confidence": idn.get("confidence", ""),
            "canonical_name": idn.get("canonical_name", ""),
            "brand": _idn_val(idn, "brand"),
            "model": _idn_val(idn, "model"),
            "mpn": _idn_val(idn, "mpn"),
            "gtins": _format_val(_idn_val(idn, "gtins")),
            "category_path": "/".join(idn.get("category_path") or []) if isinstance(idn.get("category_path"), list) else "",
            "verified_count": r.verified_count,
            "conflict_count": r.conflict_count,
            "unknown_count": r.unknown_count,
            "duration_ms": r.duration_ms,
            "cost_usd": r.cost_usd,
            "error": r.error or "",
        }
        for section in ("core", "attributes", "extra"):
            block = doc.get(section)
            if not isinstance(block, Mapping):
                continue
            for key, fobj in block.items():
                if not isinstance(fobj, Mapping):
                    continue
                val_col = f"{section}.{key}"
                st_col = f"{section}.{key}__status"
                if val_col not in seen_dyn:
                    seen_dyn.add(val_col)
                    dynamic_cols.append(val_col)
                    dynamic_cols.append(st_col)
                row[val_col] = _format_val(fobj.get("value"), fobj.get("unit"))
                row[st_col] = fobj.get("status", "")
        rows.append(row)

    return fixed_cols + dynamic_cols, rows


def _idn_val(idn: Mapping[str, Any], key: str) -> Any:
    obj = idn.get(key)
    if isinstance(obj, Mapping):
        return obj.get("value")
    return obj


def _format_val(value: Any, unit: Any = None) -> Any:
    if value is None:
        return ""
    if isinstance(value, list):
        return "; ".join(str(x) for x in value)
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False)
    if unit:
        return f"{value} {unit}"
    return value


def build_conflict_report(results: Sequence[BatchRowResult], summary: BatchSummary) -> dict[str, Any]:
    """Build a structured JSON conflict/unknown/error report for a batch run."""
    conflicts: list[dict[str, Any]] = []
    unknowns: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []

    for r in results:
        if r.status == "error":
            errors.append({
                "row_index": r.row_index,
                "query": r.query,
                "error": r.error or "unknown error",
            })
            continue
        doc = r.doc or {}
        for section in ("core", "attributes", "extra"):
            block = doc.get(section)
            if not isinstance(block, Mapping):
                continue
            for key, fobj in block.items():
                if not isinstance(fobj, Mapping):
                    continue
                st = fobj.get("status")
                if st == "conflict":
                    conflicts.append({
                        "row_index": r.row_index,
                        "query": r.query,
                        "run_id": r.run_id,
                        "field": f"{section}.{key}",
                        "value": fobj.get("value"),
                        "unit": fobj.get("unit"),
                        "confidence": fobj.get("confidence", 0.0),
                        "candidates": fobj.get("candidates") or [],
                    })
                elif st == "unknown":
                    unknowns.append({
                        "row_index": r.row_index,
                        "query": r.query,
                        "run_id": r.run_id,
                        "field": f"{section}.{key}",
                    })

    return {
        "batch_summary": summary.to_dict(),
        "conflicts": conflicts,
        "unknowns": unknowns,
        "errors": errors,
    }


def _csv_bytes(results: Sequence[BatchRowResult]) -> bytes:
    cols, rows = _flatten_enriched_rows(results)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: _safe_csv_cell(v) for k, v in row.items()})
    return buf.getvalue().encode("utf-8-sig")


def _jsonl_bytes(results: Sequence[BatchRowResult]) -> bytes:
    lines = [json.dumps(r.to_dict(), ensure_ascii=False, default=str) for r in results]
    return ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")


def _xlsx_bytes(results: Sequence[BatchRowResult], summary: BatchSummary) -> bytes:
    try:
        import openpyxl  # type: ignore[import-untyped]
    except ImportError as exc:
        raise RuntimeError("openpyxl is required for .xlsx support: pip install 'pte[batch]'") from exc

    wb = openpyxl.Workbook()

    # Sheet 1: Enriched
    ws_enr = wb.active
    ws_enr.title = "Enriched"
    cols, rows = _flatten_enriched_rows(results)
    ws_enr.append([_safe_excel_cell(c) for c in cols])
    for row in rows:
        ws_enr.append([_safe_excel_cell(row.get(c, "")) for c in cols])
    ws_enr.freeze_panes = "A2"
    if cols:
        ws_enr.auto_filter.ref = ws_enr.dimensions

    # Sheet 2: Conflicts & Unknowns
    ws_cu = wb.create_sheet(title="Conflicts & Unknowns")
    report = build_conflict_report(results, summary)
    ws_cu.append(["type", "row_index", "query", "run_id", "field", "detail"])
    for c in report["conflicts"]:
        detail = json.dumps(c.get("candidates") or [], ensure_ascii=False, default=str)
        ws_cu.append([
            "conflict",
            c["row_index"],
            _safe_excel_cell(c["query"]),
            _safe_excel_cell(c.get("run_id") or ""),
            _safe_excel_cell(c["field"]),
            _safe_excel_cell(detail),
        ])
    for u in report["unknowns"]:
        ws_cu.append([
            "unknown",
            u["row_index"],
            _safe_excel_cell(u["query"]),
            _safe_excel_cell(u.get("run_id") or ""),
            _safe_excel_cell(u["field"]),
            "",
        ])
    for e in report["errors"]:
        ws_cu.append([
            "error",
            e["row_index"],
            _safe_excel_cell(e["query"]),
            "",
            "",
            _safe_excel_cell(e.get("error") or ""),
        ])
    ws_cu.freeze_panes = "A2"
    ws_cu.auto_filter.ref = ws_cu.dimensions

    # Sheet 3: Summary
    ws_sum = wb.create_sheet(title="Summary")
    ws_sum.append(["metric", "value"])
    for k, v in summary.to_dict().items():
        ws_sum.append([_safe_excel_cell(k), _safe_excel_cell(v)])

    buf = io.BytesIO()
    wb.save(buf)
    wb.close()
    return buf.getvalue()


def export_batch_bytes(results: Sequence[BatchRowResult], summary: BatchSummary, fmt: str) -> bytes:
    """Export batch results to bytes in 'csv', 'jsonl', or 'xlsx' format."""
    norm = fmt.strip().lower()
    if norm == "csv":
        return _csv_bytes(results)
    if norm in ("jsonl", "ndjson"):
        return _jsonl_bytes(results)
    if norm == "xlsx":
        return _xlsx_bytes(results, summary)
    raise ValueError(f"Unsupported export format '{fmt}'. Supported: csv, jsonl, xlsx")


def write_enriched_csv(path: Path | str, results: Sequence[BatchRowResult]) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(_csv_bytes(results))
    return out


def write_enriched_jsonl(path: Path | str, results: Sequence[BatchRowResult]) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(_jsonl_bytes(results))
    return out


def write_enriched_xlsx(path: Path | str, results: Sequence[BatchRowResult], summary: BatchSummary) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(_xlsx_bytes(results, summary))
    return out
