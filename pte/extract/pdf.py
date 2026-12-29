"""PDF text and table extraction supporting pdfplumber and optional docling engines."""
from __future__ import annotations

import asyncio
import io
import os
import re
import tempfile
import threading
from typing import Any, Literal

from ..normalize import UNIT_TABLE

PdfEngine = Literal["auto", "pdfplumber", "docling"]

_EXTRA_UNITS = frozenset({"%", "db", "db(a)", "°c", "hz", "khz", "mhz", "ghz", "bar", "psi", "ip"})
_KNOWN_UNITS = frozenset(UNIT_TABLE.keys()) | _EXTRA_UNITS
_KV_HEADER_KEYS = frozenset({"parameter", "attribute", "property", "specification", "spec", "name", "field"})
_KV_HEADER_VALS = frozenset({"value", "spec", "specification", "details", "rating"})
_UNIT_HEADERS = frozenset({"unit", "units", "uom", "одиниця", "од.", "einheit"})
_NUM_RE = re.compile(r"\d")

_DOCLING_LOCK = threading.Lock()
_DOCLING_CONVERTER: Any = None


def _clean_cell(cell: Any) -> str:
    if cell is None:
        return ""
    s = str(cell).replace("\r", " ").replace("\n", " ")
    return re.sub(r"\s+", " ", s).strip()


def _clean_grid(rows: list[list[str | None]]) -> list[list[str]]:
    cleaned = [[_clean_cell(c) for c in row] for row in rows if row]
    # drop empty rows
    cleaned = [r for r in cleaned if any(c for c in r)]
    if not cleaned:
        return []
    ncols = max(len(r) for r in cleaned)
    # pad rows
    cleaned = [r + [""] * (ncols - len(r)) for r in cleaned]
    # drop empty columns
    keep_cols = [i for i in range(ncols) if any(r[i] for r in cleaned)]
    if not keep_cols:
        return []
    return [[r[i] for i in keep_cols] for r in cleaned]


def _is_unit_token(tok: str) -> bool:
    t = tok.strip().lower().rstrip(".")
    return bool(t) and t in _KNOWN_UNITS


def _is_kv_header(k: str, v: str) -> bool:
    return k.strip().lower().rstrip(":： ") in _KV_HEADER_KEYS and v.strip().lower() in _KV_HEADER_VALS


def _is_three_col_unit_table(grid: list[list[str]]) -> bool:
    if not grid or len(grid[0]) != 3:
        return False
    first_unit_hdr = grid[0][2].strip().lower().rstrip(":： ") in _UNIT_HEADERS
    if first_unit_hdr:
        return True
    data_rows = grid[1:] if len(grid) > 1 and _is_kv_header(grid[0][0], grid[0][1]) else grid
    non_empty_u = [r[2] for r in data_rows if r[2]]
    if not non_empty_u:
        return False
    hits = sum(1 for u in non_empty_u if _is_unit_token(u))
    return (hits / len(non_empty_u)) >= 0.6


def format_table_rows(rows: list[list[str | None]]) -> list[str]:
    grid = _clean_grid(rows)
    if not grid:
        return []
    ncols = len(grid[0])
    out: list[str] = []

    if ncols == 2:
        for k, v in grid:
            if not k or not v:
                continue
            if _is_kv_header(k, v):
                continue
            key = k.rstrip(":： ").strip()
            if key:
                out.append(f"{key}: {v}")
        return out

    if ncols == 3 and _is_three_col_unit_table(grid):
        start_idx = 0
        if grid[0][2].strip().lower().rstrip(":： ") in _UNIT_HEADERS or _is_kv_header(grid[0][0], grid[0][1]):
            start_idx = 1
        for k, v, u in grid[start_idx:]:
            if not k or not v:
                continue
            key = k.rstrip(":： ").strip()
            if not key:
                continue
            if u and not v.lower().endswith(u.lower()) and _NUM_RE.search(v):
                val = f"{v} {u}"
            elif u and not v.lower().endswith(u.lower()):
                val = f"{v} {u}"
            else:
                val = v
            out.append(f"{key}: {val}")
        return out

    # Multi-column comparison table -> Markdown table
    header = grid[0]
    out.append("| " + " | ".join(header) + " |")
    out.append("| " + " | ".join("---" for _ in header) + " |")
    for row in grid[1:]:
        out.append("| " + " | ".join(row) + " |")
    return out


def _bbox_inside(obj: dict[str, Any], bbox: tuple[float, float, float, float]) -> bool:
    x0, top, x1, bottom = bbox
    ox0 = obj.get("x0")
    ox1 = obj.get("x1")
    otop = obj.get("top")
    obottom = obj.get("bottom")
    if ox0 is None or ox1 is None or otop is None or obottom is None:
        return False
    cx = (ox0 + ox1) / 2.0
    cy = (otop + obottom) / 2.0
    return x0 <= cx <= x1 and top <= cy <= bottom


def _extract_with_pdfplumber(data: bytes, max_pages: int = 40) -> str:
    import pdfplumber

    parts: list[str] = []
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        for page in pdf.pages[:max_pages]:
            page_area = float(page.width or 0) * float(page.height or 0)
            excluded_bboxes: list[tuple[float, float, float, float]] = []
            table_blocks: list[str] = []

            try:
                found_tables = page.find_tables() or []
            except Exception:
                found_tables = []

            for tbl in found_tables:
                try:
                    raw_rows = tbl.extract() or []
                except Exception:
                    continue
                grid = _clean_grid(raw_rows)
                if not grid or len(grid[0]) < 2:
                    continue
                bbox = getattr(tbl, "bbox", None)
                if bbox and page_area > 0:
                    w = max(0.0, float(bbox[2]) - float(bbox[0]))
                    h = max(0.0, float(bbox[3]) - float(bbox[1]))
                    if (w * h) >= 0.92 * page_area:
                        continue
                lines = format_table_rows(raw_rows)
                if not lines:
                    continue
                is_type_c = len(grid[0]) >= 3 and not _is_three_col_unit_table(grid)
                if is_type_c and bbox:
                    excluded_bboxes.append(tuple(float(x) for x in bbox))
                table_blocks.append("\n".join(lines))

            if excluded_bboxes:
                try:
                    filtered = page.filter(lambda obj: not any(_bbox_inside(obj, bb) for bb in excluded_bboxes))
                    base_text = filtered.extract_text() or ""
                except Exception:
                    base_text = page.extract_text() or ""
            else:
                base_text = page.extract_text() or ""

            if base_text.strip():
                parts.append(base_text.strip())
            for block in table_blocks:
                parts.append(block)

    return "\n".join(parts)


def _get_docling_converter() -> Any:
    global _DOCLING_CONVERTER
    if _DOCLING_CONVERTER is not None:
        return _DOCLING_CONVERTER
    with _DOCLING_LOCK:
        if _DOCLING_CONVERTER is None:
            from docling.document_converter import DocumentConverter

            _DOCLING_CONVERTER = DocumentConverter()
    return _DOCLING_CONVERTER


def _extract_with_docling(data: bytes, max_pages: int = 40) -> str:
    tmp_path: str | None = None
    try:
        converter = _get_docling_converter()
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tf:
            tmp_path = tf.name
            tf.write(data)
        result = converter.convert(tmp_path)
        doc = result.document
        parts: list[str] = []
        md = doc.export_to_markdown() if hasattr(doc, "export_to_markdown") else ""
        if md and md.strip():
            parts.append(md.strip())
        for tbl in getattr(doc, "tables", None) or []:
            try:
                df = tbl.export_to_dataframe()
                rows: list[list[str | None]] = [list(df.columns)] + df.values.tolist()
                lines = format_table_rows(rows)
                if lines:
                    parts.append("\n".join(lines))
            except Exception:
                continue
        text = "\n".join(parts).strip()
        return text if text else _extract_with_pdfplumber(data, max_pages=max_pages)
    except Exception:
        return _extract_with_pdfplumber(data, max_pages=max_pages)
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def pdf_to_text(data: bytes, *, engine: PdfEngine = "pdfplumber", max_pages: int = 40) -> str:
    if engine in ("docling", "auto"):
        return _extract_with_docling(data, max_pages=max_pages)
    return _extract_with_pdfplumber(data, max_pages=max_pages)


async def extract_pdf_text_async(data: bytes, *, engine: PdfEngine = "pdfplumber", max_pages: int = 40) -> str:
    return await asyncio.to_thread(pdf_to_text, data, engine=engine, max_pages=max_pages)
