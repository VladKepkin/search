"""R0: Query understanding. Turns a noisy product name into a structured hypothesis + query variants."""
from __future__ import annotations

import re
from collections.abc import Sequence

from .gtin import find_gtins, normalize_gtin
from .models import Identifiers, QueryHypothesis, QueryVariant
from .ontology import (
    BRAND_LEXICON,
    CATEGORIES,
    AttrSpec,
    brand_domains,
    detect_category as _ontology_detect_category,
    specs_for,
)

ASIN_RE = re.compile(r"\b(B0[A-Z0-9]{8})\b")
MODEL_TOKEN_RE = re.compile(r"[A-Za-z]{1,6}[- ]?\d{1,5}[A-Za-z0-9\-/.]*|\d+[A-Za-z][A-Za-z0-9\-/.]{2,}")
SERIES_WORDS = {"professional"}
STORAGE_BARE_RE = re.compile(r"^(64|128|256|512|1024|2048)$")
VARIANT_WORDS = {
    "color": [
        "black", "white", "blue", "red", "green", "gray", "grey", "silver", "gold",
        "чорний", "білий", "синій", "сірий", "черный", "белый", "серый",
        "schwarz", "weiß", "blau",
    ],
    "kit": [
        "solo", "body only", "bare tool", "tool only", "unit only",
        "без акб", "без акумулятора", "каркас", "ohne akku",
        "l-boxx", "combo kit", "kit", "набір", "набор",
    ],
    "storage_gb": [
        r"\b(\d{2,4})\s?(gb|гб|tb|тб)\b",
        r"(?<![\w.])(64|128|256|512|1024|2048)(?![\w.])",
    ],
    "battery_capacity_ah": [
        r"(?<![\w.,])(\d{1,2}(?:[.,]\d)?)\s*(?:ah|а·г|аг|ач)(?![\w])",
    ],
    "region": [
        r"\((eu|us|uk|jp|cn|hk|in|ua|global)\)",
        r"\b(eu|us|uk|jp|global)\s+version\b",
        r"\b(LL/A|ZD/A|FD/A|CH/A|ZA/A|J/A|B/A|HN/A|ZP/A|KH/A|AE/A|AA/A|TH/A|MY/A|SG/A|VN/A|ID/A|TU/A|PM/A|RO/A|SE/A|GR/A|PL/A|CZ/A|HU/A|RM/A|SL/A|SO/A|D/A|F/A|IP/A|Q/A|QL/A|QM/A|FN/A|Y/A|T/A|TX/A|TY/A|TZ/A|X/A|C/A|VC/A|E/A|LA/A|LE/A|BZ/A|BR/A|BE/A)\b",
    ],
}
_KIT_PACK_RE = re.compile(r"\b(\d+)\s*[xх×]\s*(\d+(?:[.,]\d+)?)\s*(?:ah|а·г|аг|ач)\b", re.I)
_STOP_MODEL_WORDS = {
    w for axis in ("color", "kit") for w in VARIANT_WORDS[axis]
    if not (w.startswith(r"\b") or w.startswith("(?<!") or w.startswith(r"\("))
}
_BRAND_DISPLAY: dict[str, str] = {
    "sk hynix": "SK Hynix",
    "lg": "LG",
    "hp": "HP",
    "dewalt": "DeWalt",
    "skf": "SKF",
    "nvidia": "NVIDIA",
    "amd": "AMD",
    "delonghi": "DeLonghi",
    "msi": "MSI",
}
_MEM_CONTEXT_RE = re.compile(
    r"\b(ddr3|ddr4|ddr5|lpddr4|lpddr5|rdimm|lrdimm|udimm|sodimm|so-dimm|ecc)\b",
    re.I,
)
_MEM_SPEC_STOP_RE = re.compile(
    r"^(?:\d{1,4}(?:gb|гб|tb|тб)|ddr[345]l?|lpddr[45]x?|pc[345]l?-?\d{4,5}[a-z]*|"
    r"\d{3,5}(?:mhz|mt/s|mts)?|ecc|reg|registered|rdimm|lrdimm|udimm|sodimm|so-dimm|"
    r"dimm|unbuffered|[124]rx\d{1,2}|cl\d{2}|1\.\d+v)$",
    re.I,
)
_MEM_MODIFIER_RE = re.compile(r"\b(ecc|reg|rdimm|udimm|lrdimm|sodimm|so-dimm)\b", re.I)
_MPN_EXCLUDE_PREFIX_RE = re.compile(r"^(?:ddr|pc|lpddr|usb)", re.I)
_MPN_UNIT_SUFFIX_RE = re.compile(r"^\d+(?:\.\d+)?(?:mhz|ghz|khz|mt/s|mts|gb|tb|mb|mah|wh|w|v|mm|cm|kg|g)$", re.I)
_MPN_TOKEN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9+\-/.]*[A-Za-z0-9]$")
TRANSLIT = str.maketrans({"а": "a", "в": "b", "е": "e", "к": "k", "м": "m", "н": "h", "о": "o", "р": "p", "с": "c", "т": "t", "х": "x", "у": "y",
                          "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H", "О": "O", "Р": "P", "С": "C", "Т": "T", "Х": "X", "У": "Y"})


def normalize_model(m: str | None) -> str | None:
    if not m:
        return None
    return re.sub(r"[\s\-_/.]", "", m).upper()


def detect_brand(text: str) -> str | None:
    low = text.lower()
    candidates = sorted(
        ((alias, brand) for brand, info in BRAND_LEXICON.items() for alias in info["aliases"]),
        key=lambda item: len(item[0]),
        reverse=True,
    )
    for a, brand in candidates:
        if re.search(rf"(?<![a-z]){re.escape(a)}(?![a-z])", low):
            return _BRAND_DISPLAY.get(brand, brand.title())
    # heuristic: first capitalized token that is not a model code
    for tok in text.split():
        if tok[:1].isupper() and not re.search(r"\d", tok) and len(tok) > 2:
            return tok
    return None


def extract_mpn(text: str, brand: str | None = None) -> str | None:
    t = text
    if brand:
        t = re.sub(re.escape(brand), " ", t, flags=re.I)
    for raw_tok in t.split():
        tok = raw_tok.strip(",;:()[]{}")
        if not _MPN_TOKEN_RE.match(tok):
            continue
        if _MPN_EXCLUDE_PREFIX_RE.match(tok) or _MPN_UNIT_SUFFIX_RE.match(tok):
            continue
        if not (re.search(r"[A-Za-z]", tok) and re.search(r"\d", tok)):
            continue
        alnum = re.sub(r"[^A-Za-z0-9]", "", tok)
        digits = sum(1 for ch in alnum if ch.isdigit())
        # Strict enough to catch MPNs like M393A4K40BB1-CRC, HMA82GR7AFR8N-UH,
        # 6ES7214-1AG40-0XB0, 06019H3002, C53UiG+5HPaxD2HPaxD without grabbing WH-1000XM5 (alnum len 9).
        if len(alnum) >= 10 and digits >= 2:
            return tok
    return None


def detect_category(text: str, brand: str | None = None) -> tuple[str, float]:
    return _ontology_detect_category(text, brand)


def extract_model(text: str, brand: str | None) -> tuple[str | None, list[str]]:
    t = text
    if brand:
        t = re.sub(re.escape(brand), " ", t, flags=re.I)
    # fix mixed-script codes like "GSR 12V-35" typed with Cyrillic letters: translit only tokens that mix digits and Cyrillic
    t_lat = " ".join(tok.translate(TRANSLIT) if re.search(r"[А-Яа-я]", tok) and re.search(r"\d", tok) else tok for tok in t.split())
    variant_tokens: list[str] = []
    seen_axes: set[str] = set()

    def _add_vt(axis: str, val: str) -> None:
        tok = f"{axis}={val}"
        if tok not in variant_tokens:
            variant_tokens.append(tok)
        seen_axes.add(axis)

    is_memory = bool(_MEM_CONTEXT_RE.search(t_lat))
    for axis, words in VARIANT_WORDS.items():
        for w in words:
            if w.startswith(r"\b") or w.startswith("(?<!") or w.startswith(r"\("):
                m = re.search(w, t_lat, re.I)
                if not m:
                    continue
                if axis == "storage_gb":
                    num = int(m.group(1))
                    unit = (m.group(2) if m.lastindex and m.lastindex >= 2 else "").lower()
                    if unit in ("tb", "тб"):
                        num *= 1024
                    target_axis = "capacity_gb" if is_memory else "storage_gb"
                    if target_axis not in seen_axes:
                        _add_vt(target_axis, str(num))
                elif axis == "battery_capacity_ah":
                    try:
                        val = float(m.group(1).replace(",", "."))
                    except ValueError:
                        continue
                    if 0.5 <= val <= 20.0:
                        _add_vt("battery_capacity_ah", f"{val:g}")
                elif axis == "region":
                    _add_vt("region", m.group(1).upper() if "/" in m.group(1) else m.group(1).lower())
                else:
                    _add_vt(axis, m.group(1).lower())
            elif re.search(rf"(?<!\w){re.escape(w)}(?!\w)", t_lat, re.I):
                _add_vt(axis, w.lower())
    m_pack = _KIT_PACK_RE.search(t_lat)
    if m_pack:
        _add_vt("kit", m_pack.group(0).lower().replace(" ", ""))
    if is_memory:
        for mod in _MEM_MODIFIER_RE.findall(t_lat):
            _add_vt("memory_flag", mod.lower())
    codes = MODEL_TOKEN_RE.findall(t_lat)
    if not codes:
        # fallback: strip variant words and take the remainder
        rem = t_lat
        for vt in variant_tokens:
            rem = re.sub(re.escape(vt.split("=", 1)[1]), " ", rem, flags=re.I)
        rem = re.sub(r"\s+", " ", rem).strip(" ,.-")
        return (rem or None), variant_tokens
    # model = longest contiguous span starting at first code, up to 4 tokens, excluding variant words
    first_code = codes[0]
    first_alnum = re.sub(r"[^A-Za-z0-9]", "", first_code)
    first_is_mpn = bool(
        is_memory
        and len(first_alnum) >= 8
        and re.search(r"[A-Za-z]", first_alnum)
        and re.search(r"\d", first_alnum)
    )
    start = t_lat.find(first_code)
    tail = t_lat[start:].split()
    keep = []
    for idx, tok in enumerate(tail[:4]):
        tl = tok.lower().strip(",.")
        if first_is_mpn and idx > 0 and _MEM_SPEC_STOP_RE.match(tl):
            break
        if STORAGE_BARE_RE.match(tl) or tl in _STOP_MODEL_WORDS:
            break
        if tl in SERIES_WORDS:
            continue
        keep.append(tok)
    model = " ".join(keep).strip(" ,.-")
    return model, variant_tokens


def generate_variants(
    brand: str | None,
    model: str | None,
    model_norm: str | None,
    category: str,
    langs: list[str],
    raw: str,
    domains: list[str] | None = None,
) -> list[QueryVariant]:
    out: list[QueryVariant] = []
    seen = set()

    def add(text: str, purpose="anchor", lang="en", target=None, template_id: str | None = None):
        key = text.lower()
        if text and key not in seen:
            seen.add(key)
            out.append(QueryVariant(text=text, purpose=purpose, lang=lang, target_field=target, template_id=template_id))

    if domains is None:
        domains = brand_domains(brand)
    b = brand or ""
    if model:
        add(f'{b} "{model}"'.strip(), template_id="anchor_brand_model_exact")
        add(f"{b} {model}".strip(), template_id="anchor_brand_model")
        if domains:
            add(f'site:{domains[0]} "{model}"', purpose="anchor", lang="en", template_id="site_brand")
        add(f'"{model}" specifications', template_id="retail_specs")
        add(f'"{model}" datasheet pdf', template_id="datasheet_pdf")
        add(f"{b} {model} technical data".strip(), template_id="technical_data")
        if model_norm and model_norm != model.replace(" ", ""):
            add(f"{b} {model_norm}".strip(), template_id="anchor_brand_model_norm")
        if "de" in langs:
            add(f"{b} {model} technische Daten".strip(), lang="de", template_id="retail_specs_de")
        if "uk" in langs:
            add(f"{b} {model} характеристики".strip(), lang="uk", template_id="retail_specs_uk")
        for d in domains[1:3]:
            add(f'site:{d} "{model}"', purpose="harvest", lang="en", template_id="site_brand_harvest")
    add(raw, template_id="raw_query")
    return out


def _extract_hint_gtins(hints: dict) -> list[str]:
    raw_items: list[str] = []
    for key in ("gtin", "gtins"):
        val = hints.get(key)
        if not val:
            continue
        if isinstance(val, str):
            raw_items.append(val)
        elif isinstance(val, (list, tuple, set)):
            raw_items.extend(str(x) for x in val if x is not None)
    out: list[str] = []
    for item in raw_items:
        norm = normalize_gtin(item)
        if norm and norm not in out:
            out.append(norm)
    return out


def understand(name: str, hints: dict | None = None) -> QueryHypothesis:
    hints = hints or {}
    raw = name.strip()
    norm = re.sub(r"\s+", " ", raw)
    gtins = find_gtins(norm)
    for g in _extract_hint_gtins(hints):
        if g not in gtins:
            gtins.append(g)
    mpn_hint = hints.get("mpn") or hints.get("sku")
    mpn = str(mpn_hint).strip() if isinstance(mpn_hint, str) and mpn_hint.strip() else None
    ids = Identifiers(
        gtins=gtins,
        mpn=mpn,
        asin=(ASIN_RE.search(norm) or [None, None])[1] if ASIN_RE.search(norm) else None,
    )
    text_wo_ids = norm
    for g in ids.gtins:
        text_wo_ids = text_wo_ids.replace(g, " ")
    brand = hints.get("brand") or detect_brand(text_wo_ids)
    if ids.mpn is None:
        ids.mpn = extract_mpn(text_wo_ids, brand)
    category, cat_conf = (hints["category"], 1.0) if hints.get("category") else detect_category(text_wo_ids, brand)
    model, variant_tokens = extract_model(text_wo_ids, brand)
    langs = BRAND_LEXICON.get((brand or "").lower(), {}).get("langs", ["en"])
    model_norm = normalize_model(model)
    return QueryHypothesis(
        raw=raw, normalized=norm, brand=brand, model=model, model_normalized=model_norm,
        variant_tokens=variant_tokens, identifiers=ids, category=category, category_confidence=cat_conf,
        variants=generate_variants(brand, model, model_norm, category, langs, norm),
    )


def hole_queries(
    brand: str | None,
    model: str,
    mpn: str | None,
    field_key: str,
    category: str,
    langs: list[str],
    *,
    spec: AttrSpec | None = None,
) -> list[QueryVariant]:
    if spec is None:
        spec = next((s for s in specs_for(category) if s.key == field_key), None)
    words = spec.human if spec and spec.human else {"en": (spec.synonyms[0] if spec and spec.synonyms else field_key.replace("_", " "))}
    out = [QueryVariant(text=f'"{model}" {words.get("en", field_key)}', purpose="hole", lang="en", target_field=field_key, template_id="hole_field")]
    for lang in langs:
        if lang != "en" and lang in words:
            out.append(QueryVariant(text=f'"{model}" {words[lang]}', purpose="hole", lang=lang, target_field=field_key, template_id=f"hole_field_{lang}"))
    if mpn:
        out.append(QueryVariant(text=f'"{mpn}" {words.get("en", field_key)}', purpose="hole", lang="en", target_field=field_key, template_id="hole_mpn_field"))
    if spec and "datasheet" in spec.expected_in:
        out.append(QueryVariant(text=f"{brand or ''} {model} datasheet".strip(), purpose="hole", lang="en", target_field=field_key, template_id="hole_datasheet"))
    return out


def generic_discovery_queries(
    brand: str | None,
    model: str,
    mpn: str | None = None,
    langs: Sequence[str] = ("en",),
) -> list[QueryVariant]:
    head = " ".join(x for x in (brand, model) if x).strip() or model
    out = [
        QueryVariant(
            text=f"{head} specifications datasheet pdf",
            purpose="hole",
            lang="en",
            target_field=None,
            template_id="hole_generic_discovery",
        )
    ]
    if mpn and normalize_model(mpn) != normalize_model(model):
        out.append(
            QueryVariant(
                text=f'"{mpn}" specifications datasheet pdf',
                purpose="hole",
                lang="en",
                target_field=None,
                template_id="hole_generic_mpn_discovery",
            )
        )
    return out
