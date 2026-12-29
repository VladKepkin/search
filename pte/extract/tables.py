"""Key-value spec extraction from readable text (tables were flattened to 'key: value' lines by the fetcher).

Produces raw (key, value, span) triples; ontology mapping happens in the pipeline.
"""
from __future__ import annotations

import re

KV_LINE = re.compile(r"^\s*([^:\n]{2,60}?)\s*[:：]\s*(.{1,200}?)\s*$")
# inline patterns like "Weight 0.59 kg" / "Max. torque (hard/soft): 35 / 20 Nm"
INLINE = re.compile(r"(?i)\b(weight|gewicht|вага|вес|voltage|spannung|напруга|torque|drehmoment|крутний момент|no-load speed|leerlaufdrehzahl|warranty|garantie|гарантія|гарантия)\b[^\n:]{0,25}?[:\s]\s*([\d.,]+\s*(?:/\s*[\d.,]+\s*)?[A-Za-zА-Яа-я·⁻¹/]{0,8})")

CONTEXT_HINTS: list[tuple[str, re.Pattern[str]]] = [
    ("net_without_battery", re.compile(
        r"(?i)\b(?:excl\.?\s*batt(?:ery|eries)?|without\s+batt(?:ery|eries)?|no\s+batt(?:ery|eries)?|"
        r"w/o\s+batt(?:ery)?|ohne\s+akku|без\s+акум\w*|без\s+батар\w*|bare\s+tool|body\s+only|"
        r"net(?:\s+weight)?)\b"
    )),
    ("with_battery", re.compile(
        r"(?i)\b(?:incl\.?\s*batt(?:ery|eries)?|with\s+batt(?:ery|eries)?|w/\s*batt(?:ery)?|"
        r"mit\s+akku|з\s+акум\w*|с\s+акум\w*|з\s+батар\w*|с\s+батар\w*|gross(?:\s+weight)?)\b"
    )),
    ("package", re.compile(
        r"(?i)\b(?:packag(?:e|ing)|shipping|boxed|упаков\w*|коробк\w*|verpack\w*)\b"
    )),
]

_DIM_KEY_RE = re.compile(
    r"(?i)\b(?:dimensions?|size|measurements?|розміри|габарити|размеры|abmessungen|maße|wymiary)\b"
)
_DIM_UNIT_TOKEN = r'(?:mm|мм|cm|см|m|м|in(?:ch(?:es)?)?|["″])'
_DIM_TRIPLE_RE = re.compile(
    rf"^\s*(\d+(?:[.,]\d+)?)\s*({_DIM_UNIT_TOKEN})?\s*[xх×*]\s*"
    rf"(\d+(?:[.,]\d+)?)\s*({_DIM_UNIT_TOKEN})?\s*[xх×*]\s*"
    rf"(\d+(?:[.,]\d+)?)\s*({_DIM_UNIT_TOKEN})?\b",
    re.IGNORECASE,
)
_KEY_UNIT_RE = re.compile(rf"(?i)[\(\[,]\s*({_DIM_UNIT_TOKEN})\s*[\)\]]|\b({_DIM_UNIT_TOKEN})\s*$")
_AXIS_MAP: dict[str, str] = {
    "l": "length", "length": "length", "len": "length",
    "d": "length", "depth": "length", "t": "length", "tiefe": "length",
    "д": "length", "довжина": "length", "длина": "length",
    "г": "length", "глибина": "length", "глубина": "length",
    "dł": "length", "gł": "length",
    "w": "width", "width": "width", "b": "width", "breite": "width",
    "ш": "width", "ширина": "width", "szer": "width",
    "h": "height", "height": "height", "höhe": "height",
    "в": "height", "висота": "height", "высота": "height", "wys": "height",
}
_AXIS_ORDER_RE = re.compile(
    r"(?i)\b([a-zа-яіїєł]{1,8})\s*[xх×*]\s*([a-zа-яіїєł]{1,8})\s*[xх×*]\s*([a-zа-яіїєł]{1,8})\b"
)

SEG_SPLIT_RE = re.compile(r"(?:\s+/\s+|(?<=\))\s*/\s*|\s*[;|]\s*|,\s+)")
_NUM_IN_SEG_RE = re.compile(r"\d+(?:[.,]\d+)?")
_SEG_NUM_UNIT_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s*([A-Za-zА-Яа-яЁёіІїЇєЄ·⁻¹/\"″]+)")
_TRAILING_UNIT_RE = re.compile(r"[\s\)]+([A-Za-zА-Яа-яЁёіІїЇєЄ·⁻¹/\"″]{1,8})\s*$")


def detect_context(text: str) -> str | None:
    """Return the first matching context hint for a key/value/span string."""
    for ctx, pat in CONTEXT_HINTS:
        if pat.search(text):
            return ctx
    return None


def _detect_axis_order(key: str) -> tuple[str, str, str]:
    for m in _AXIS_ORDER_RE.finditer(key):
        toks = [m.group(i).lower() for i in (1, 2, 3)]
        if all(t in _AXIS_MAP for t in toks):
            mapped = (_AXIS_MAP[toks[0]], _AXIS_MAP[toks[1]], _AXIS_MAP[toks[2]])
            if len(set(mapped)) == 3:
                return mapped
    return ("length", "width", "height")


def _fmt_dim_value(num: str, unit: str) -> str:
    return f"{num}{unit}" if unit in ('"', "″") else f"{num} {unit}"


def split_dimensions(key: str, value: str) -> list[tuple[str, str, str | None]]:
    """Split 'Dimensions: 132 x 51 x 177 mm' -> [('length', '132 mm', ctx), ...]."""
    if not _DIM_KEY_RE.search(key):
        return [(key, value, None)]
    m = _DIM_TRIPLE_RE.match(value)
    if not m:
        return [(key, value, None)]
    v1, u1, v2, u2, v3, u3 = m.groups()
    key_unit_m = _KEY_UNIT_RE.search(key)
    key_unit = (key_unit_m.group(1) or key_unit_m.group(2)) if key_unit_m else None
    common_unit = u3 or u2 or u1 or key_unit
    if not common_unit:
        return [(key, value, None)]
    axes = _detect_axis_order(key)
    ctx = detect_context(f"{key} {value}")
    vals = [(v1, u1 or common_unit), (v2, u2 or common_unit), (v3, u3 or common_unit)]
    return [(axis, _fmt_dim_value(v, u), ctx) for axis, (v, u) in zip(axes, vals)]


def split_multi_context(key: str, value: str) -> list[tuple[str, str, str | None]]:
    """Split 'Weight: 0.59 (excl. battery) / 0.8 (with battery) kg' into per-context pairs."""
    segs = [s.strip() for s in SEG_SPLIT_RE.split(value) if s.strip()]
    if len(segs) < 2:
        return [(key, value, None)]
    parsed: list[tuple[str, str | None]] = []
    for seg in segs:
        if _NUM_IN_SEG_RE.search(seg):
            ctx = detect_context(seg)
            if ctx is not None:
                parsed.append((seg, ctx))
    contexts = {ctx for _, ctx in parsed if ctx is not None}
    if len(parsed) < 2 or len(contexts) < 2:
        return [(key, value, None)]
    tu_m = _TRAILING_UNIT_RE.search(value)
    shared_unit = tu_m.group(1) if tu_m else None
    out: list[tuple[str, str, str | None]] = []
    for seg, ctx in parsed:
        if _SEG_NUM_UNIT_RE.search(seg):
            out.append((key, seg, ctx))
        elif shared_unit:
            num_m = _NUM_IN_SEG_RE.search(seg)
            if num_m:
                out.append((key, f"{num_m.group(0)} {shared_unit}", ctx))
            else:
                out.append((key, seg, ctx))
        else:
            out.append((key, seg, ctx))
    return out


def expand_kv_pair(key: str, value: str, span: str) -> list[tuple[str, str, str, str | None]]:
    """Expand a KV triple via split_hard_soft -> split_dimensions -> split_multi_context."""
    hs = split_hard_soft(key, value)
    if len(hs) > 1:
        return [(k, v, span, detect_context(f"{k} {v}")) for k, v in hs]
    dims = split_dimensions(key, value)
    if len(dims) > 1:
        return [(k, v, span, ctx) for k, v, ctx in dims]
    mc = split_multi_context(key, value)
    if len(mc) > 1:
        return [(k, v, span, ctx) for k, v, ctx in mc]
    return [(key, value, span, None)]


def extract_kv(text: str) -> list[tuple[str, str, str]]:
    triples: list[tuple[str, str, str]] = []
    seen = set()
    for line in text.split("\n"):
        stripped = line.strip()
        if stripped.startswith("|") and stripped.endswith("|"):
            continue
        m = KV_LINE.match(line)
        if m:
            k, v = m.group(1).strip(), m.group(2).strip()
            if len(v) > 0 and (k.lower(), v.lower()) not in seen and not v.endswith(":"):
                seen.add((k.lower(), v.lower()))
                triples.append((k, v, line.strip()))
            continue
        for m in INLINE.finditer(line):
            k, v = m.group(1), m.group(2).strip()
            if (k.lower(), v.lower()) not in seen:
                seen.add((k.lower(), v.lower()))
                triples.append((k, v, line.strip()[:200]))
    return triples


def split_hard_soft(key: str, value: str) -> list[tuple[str, str]]:
    """'Max. torque (hard/soft)': '35 / 20 Nm' -> [('max torque hard','35 Nm'), ('max torque soft','20 Nm')]"""
    m = re.match(r"^\s*([\d.,]+)\s*/\s*([\d.,]+)\s*([A-Za-z·]+)?\s*$", value)
    if m and re.search(r"(?i)hard|soft|hart|weich|жорстк|м'як", key):
        unit = m.group(3) or ""
        base = re.sub(r"(?i)\(.*?\)|hard|soft|/|hart|weich", " ", key)
        base = re.sub(r"\s+", " ", base).strip()
        return [(f"{base} hard", f"{m.group(1)} {unit}".strip()), (f"{base} soft", f"{m.group(2)} {unit}".strip())]
    return [(key, value)]
