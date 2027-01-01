"""Value normalization: numbers with units -> canonical units; strings -> canonical; equivalence tests."""
from __future__ import annotations

import re
import unicodedata
from typing import Any

from .ontology import AttrSpec, get_ontology

# unit -> (canonical_unit, factor)
UNIT_TABLE: dict[str, tuple[str, float]] = {
    # mass -> g
    "g": ("g", 1), "gram": ("g", 1), "grams": ("g", 1), "г": ("g", 1), "гр": ("g", 1),
    "kg": ("g", 1000), "кг": ("g", 1000), "kilogram": ("g", 1000),
    "lb": ("g", 453.592), "lbs": ("g", 453.592), "oz": ("g", 28.3495),
    # length -> mm
    "mm": ("mm", 1), "мм": ("mm", 1), "cm": ("mm", 10), "см": ("mm", 10), "m": ("mm", 1000), "м": ("mm", 1000),
    "in": ("in", 1), "inch": ("in", 1), "inches": ("in", 1), '"': ("in", 1), "″": ("in", 1), "дюйм": ("in", 1),
    # electrical
    "v": ("V", 1), "в": ("V", 1), "volt": ("V", 1), "volts": ("V", 1),
    "nm": ("Nm", 1), "н·м": ("Nm", 1), "нм": ("Nm", 1), "n·m": ("Nm", 1), "n.m": ("Nm", 1),
    "rpm": ("rpm", 1), "об/хв": ("rpm", 1), "об/мин": ("rpm", 1), "min-1": ("rpm", 1), "min−1": ("rpm", 1), "min⁻¹": ("rpm", 1), "/min": ("rpm", 1), "u/min": ("rpm", 1),
    "ah": ("Ah", 1), "а·г": ("Ah", 1), "mah": ("mAh", 1), "ма·г": ("mAh", 1), "мач": ("mAh", 1),
    "w": ("W", 1), "вт": ("W", 1), "kw": ("W", 1000),
    "gb": ("GB", 1), "гб": ("GB", 1), "tb": ("GB", 1024), "тб": ("GB", 1024), "mb": ("GB", 1 / 1024),
    # time -> months
    "month": ("months", 1), "months": ("months", 1), "міс": ("months", 1), "місяців": ("months", 1), "місяці": ("months", 1), "мес": ("months", 1), "monate": ("months", 1), "mo": ("months", 1),
    "year": ("months", 12), "years": ("months", 12), "yr": ("months", 12), "рік": ("months", 12), "роки": ("months", 12), "років": ("months", 12), "год": ("months", 12), "года": ("months", 12), "лет": ("months", 12), "jahre": ("months", 12), "jahr": ("months", 12), "lata": ("months", 12),
    # energy
    "wh": ("Wh", 1), "вт·год": ("Wh", 1),
    # frequency
    "hz": ("Hz", 1), "гц": ("Hz", 1), "khz": ("Hz", 1000), "mhz": ("Hz", 1_000_000), "ghz": ("Hz", 1_000_000_000),
    "mt/s": ("MT/s", 1.0), "mts": ("MT/s", 1.0),
    # acoustics & electrical
    "db": ("dB", 1), "dba": ("dB", 1), "дб": ("dB", 1),
    "ohm": ("ohm", 1), "ω": ("ohm", 1), "ом": ("ohm", 1),
    # optics, speed, temperature, volume, force, display, data rate, duration (hours)
    "mp": ("MP", 1), "мп": ("MP", 1),
    "fps": ("fps", 1),
    "mm/s": ("mm/s", 1), "мм/с": ("mm/s", 1),
    "°c": ("°C", 1),
    "l": ("L", 1), "л": ("L", 1), "ml": ("L", 0.001), "мл": ("L", 0.001),
    "kn": ("kN", 1), "кн": ("kN", 1),
    "nits": ("nits", 1), "nit": ("nits", 1), "ніт": ("nits", 1),
    "ms": ("ms", 1), "мс": ("ms", 1),
    "mbps": ("Mbps", 1), "gbps": ("Mbps", 1000),
    "h": ("h", 1), "hr": ("h", 1), "hrs": ("h", 1), "hour": ("h", 1), "hours": ("h", 1), "годин": ("h", 1), "години": ("h", 1),
    # current -> A
    "a": ("A", 1), "а": ("A", 1), "amp": ("A", 1), "amps": ("A", 1), "ampere": ("A", 1), "ампер": ("A", 1),
    "ma": ("A", 0.001), "ма": ("A", 0.001),
    # pressure -> bar
    "bar": ("bar", 1), "бар": ("bar", 1), "psi": ("bar", 0.0689476),
    "mpa": ("bar", 10.0), "мпа": ("bar", 10.0), "kpa": ("bar", 0.01), "кпа": ("bar", 0.01),
    # rotational speed alias
    "r/min": ("rpm", 1),
    # force -> kN
    "n": ("kN", 0.001), "н": ("kN", 0.001),
    # bus width / data rate
    "bit": ("bit", 1), "bits": ("bit", 1), "біт": ("bit", 1), "бит": ("bit", 1),
    "gb/s": ("GB/s", 1), "гб/с": ("GB/s", 1), "gt/s": ("GT/s", 1),
    # flow / light / percent
    "l/min": ("L/min", 1), "л/хв": ("L/min", 1), "л/мин": ("L/min", 1),
    "lm": ("lm", 1), "лм": ("lm", 1), "lumen": ("lm", 1), "lumens": ("lm", 1),
    "%": ("%", 1),
}

# convert between canonical units when the target differs (e.g. in -> mm)
CROSS: dict[tuple[str, str], float] = {
    ("in", "mm"): 25.4,
    ("mm", "in"): 1 / 25.4,
    ("mAh", "Ah"): 0.001,
    ("Ah", "mAh"): 1000,
    ("GB", "TB"): 1 / 1024,
    ("TB", "GB"): 1024,
    ("GB/s", "Mbps"): 8000.0,
    ("Mbps", "GB/s"): 1 / 8000.0,
}

NUM_RE = re.compile(r"(?<![\w.,])([-+]?\d+(?:[ ,.\u00a0]\d{3})*(?:[.,]\d+)?)(?!\d)\s*(min[\-−]1|n\.m|mm/s|[A-Za-zА-Яа-яЁёіІїЇєЄ°ωΩ·⁻¹/%\"″]{0,8})")
RANGE_SEP_RE = re.compile(r"(?<=\d)\s*[-–—−]\s*(?=\d)")
MAX_PICK_FIELDS = frozenset({"no_load_speed_rpm"})


def nfkc(s: str) -> str:
    return unicodedata.normalize("NFKC", s)


def parse_number(tok: str) -> float | None:
    t = tok.strip().replace("\u00a0", "").replace(" ", "")
    # decide decimal separator
    if "," in t and "." in t:
        if t.rfind(",") > t.rfind("."):
            t = t.replace(".", "").replace(",", ".")
        else:
            t = t.replace(",", "")
    elif "," in t:
        parts = t.split(",")
        int_part = parts[0].lstrip("+-")
        if len(parts) == 2 and len(parts[1]) == 3 and len(int_part) <= 3 and int_part != "0":  # 1,750 thousands (not 0,590)
            t = t.replace(",", "")
        else:
            t = t.replace(",", ".")
    try:
        return float(t)
    except ValueError:
        return None


def parse_quantity(raw: str, spec: AttrSpec) -> tuple[float, str] | None:
    """Return (value, canonical_unit) for the first number+unit in raw, converted to spec.unit.

    For fields in MAX_PICK_FIELDS (e.g. multi-gear no_load_speed_rpm ranges like '0 - 460 / 0 - 1,750 rpm'),
    returns the maximum value across the range.
    """
    text = RANGE_SEP_RE.sub(" – ", nfkc(raw).lower())
    text = re.sub(
        r"(?<=\d)-(?=(?:bit|bits|nm|mm|cm|kg|gb|tb|mb|hz|khz|mhz|ghz|wh|mah|ah|db|bar|psi|rpm|fps|lm|nits|біт|бит)\b)",
        " ",
        text,
    )
    pick_max = spec.key in MAX_PICK_FIELDS
    best: tuple[float, str] | None = None
    unit_vals: list[tuple[float, str, float]] = []
    bare_vals: list[float] = []
    for m in NUM_RE.finditer(text):
        num = parse_number(m.group(1))
        unit = m.group(2).strip().rstrip(".")
        if num is None:
            continue
        if unit in UNIT_TABLE:
            canon, factor = UNIT_TABLE[unit]
            eff_factor = factor
            val = num * factor
            if spec.unit and canon != spec.unit:
                if (canon, spec.unit) in CROSS:
                    cross = CROSS[(canon, spec.unit)]
                    val, canon, eff_factor = val * cross, spec.unit, factor * cross
                else:
                    continue  # unit family mismatch: skip
            if pick_max:
                unit_vals.append((val, canon, eff_factor))
                continue
            return (round(val, 4), canon)
        if not unit or unit == "/":
            if pick_max:
                bare_vals.append(num)
            elif best is None:
                best = (num, spec.unit or "")
    if pick_max:
        if unit_vals:
            max_u_val, canon, eff_factor = max(unit_vals, key=lambda x: x[0])
            max_val = max_u_val
            if bare_vals:
                max_val = max(max_val, max(bare_vals) * eff_factor)
            return (round(max_val, 4), canon)
        if bare_vals:
            return (round(max(bare_vals), 4), spec.unit or "")
        return None
    # bare number: accept only if the field has a unit and text mentions nothing conflicting
    return best


def canonical_string(s: str) -> str:
    s = nfkc(s).casefold().strip()
    s = re.sub(r"[\s\-_/]+", " ", s)
    s = re.sub(r"[^\w\s.]", "", s)
    return s.strip()


BOOL_TRUE = {"yes", "так", "да", "ja", "tak", "true", "1", "included", "в комплекті", "в комплекте"}
BOOL_FALSE = {"no", "ні", "нет", "nein", "nie", "false", "0", "not included", "without", "без", "solo", "body only", "bare tool"}

ENUMS: dict[str, dict[str, list[str]]] = dict(get_ontology().enums)
ENUMS.setdefault("motor_type", {"brushless": ["brushless", "безщітковий", "бесщеточный", "bürstenlos", "bl"], "brushed": ["brushed", "щітковий", "щеточный", "bürsten"]})


def normalize_value(raw: str, spec: AttrSpec) -> tuple[Any, str | None] | None:
    raw = raw.strip()
    if not raw:
        return None
    if spec.kind == "number":
        q = parse_quantity(raw, spec)
        return (q[0], q[1] or spec.unit) if q else None
    if spec.kind == "bool":
        c = canonical_string(raw)
        if c in BOOL_TRUE or any(c.startswith(t) for t in BOOL_TRUE):
            return (True, None)
        if c in BOOL_FALSE or any(c.startswith(t) for t in BOOL_FALSE):
            return (False, None)
        return None
    if spec.kind == "enum":
        c = canonical_string(raw)
        for canon, syns in ENUMS.get(spec.key, {}).items():
            if any(s in c for s in syns):
                return (canon, None)
        return (c, None)
    if spec.kind == "list":
        items = [i.strip() for i in re.split(r"[;,\n•]+", raw) if i.strip()]
        return (items, None) if items else None
    return (re.sub(r"\s+", " ", raw).strip(), None)


def equivalent(a: Any, b: Any, spec: AttrSpec) -> bool:
    if spec.kind == "number":
        try:
            fa, fb = float(a), float(b)
        except (TypeError, ValueError):
            return False
        if fa == fb:
            return True
        tol = spec.tolerance * max(abs(fa), abs(fb))
        return abs(fa - fb) <= max(tol, 1e-9)
    if spec.kind == "list":
        sa, sb = set(map(canonical_string, a)), set(map(canonical_string, b))
        return bool(sa) and len(sa & sb) / len(sa | sb) >= 0.8
    if spec.kind == "bool":
        return a is b
    return canonical_string(str(a)) == canonical_string(str(b))


def display_value(v: Any, spec: AttrSpec) -> Any:
    if spec.kind == "number" and isinstance(v, float) and v.is_integer():
        return int(v)
    return v
