"""Entity matcher: is this page about the same product AND the same variant?"""
from __future__ import annotations

import re

from rapidfuzz import fuzz

from .models import Anchor, AxisVerdict, EntityMatch, Identifiers, Page
from .query import normalize_model

CODE_RE = re.compile(r"\b[A-Z]{1,6}[- ]?\d{1,5}[A-Z0-9\-/.]*\b")
HTML_TITLE_RE = re.compile(r"<title[^>]*>(.*?)</title>", re.I | re.S)

VALID_STORAGE_GB: set[int] = {32, 64, 128, 256, 512, 1024, 2048, 4096}

FIELD_TO_AXIS: dict[str, str] = {
    "color": "color",
    "storage_gb": "storage_gb",
    "battery_capacity_ah": "battery_capacity_ah",
    "battery_included": "kit",
    "in_the_box": "kit",
}

# 13 base color families (EN/UK/RU/DE/PL) + common marketing finishes.
COLOR_GROUPS: dict[str, tuple[str, ...]] = {
    "black": (
        "space black", "phantom black", "obsidian black", "midnight", "obsidian",
        "graphite black", "jet black", "matte black", "titanium black", "cosmic black",
        "black", "чорний", "чорного", "чорна", "чорне", "черный", "черного", "черная",
        "черное", "schwarz", "schwarze", "schwarzer", "czarny", "czarna",
    ),
    "white": (
        "titanium white", "pearl white", "ceramic white", "phantom white", "porcelain",
        "starlight", "alpine white", "glacial white",
        "white", "білий", "білого", "біла", "біле", "белый", "белого", "белая",
        "белое", "weiß", "weiss", "weiße", "biały", "bialy", "biała",
    ),
    "gray": (
        "natural titanium", "space gray", "space grey", "graphite", "titanium gray",
        "titanium grey", "slate gray", "slate grey", "ash gray", "dark gray", "dark grey",
        "gray", "grey", "сірий", "сірого", "сіра", "сіре", "серый", "серого", "серая",
        "серое", "графіт", "графітовий", "графит", "графитовый", "grau", "szary",
    ),
    "silver": (
        "titanium silver", "moonlight silver", "mystic silver",
        "silver", "сріблястий", "срібний", "серебристый", "серебряный", "silber", "srebrny",
    ),
    "gold": (
        "desert titanium", "champagne gold", "sand gold",
        "gold", "золотий", "золотистий", "золотой", "золотистый", "złoty", "zloty",
    ),
    "rose_gold": (
        "rose gold", "rosegold", "рожеве золото", "розовое золото", "roségold",
    ),
    "blue": (
        "pacific blue", "sierra blue", "sky blue", "navy blue", "cobalt blue",
        "titanium blue", "ultramarine", "midnight blue", "navy", "azure",
        "blue", "синій", "синього", "синя", "сине", "блакитний", "голубой",
        "синий", "синего", "синяя", "blau", "niebieski",
    ),
    "red": (
        "product red", "crimson red", "ruby red", "burgundy", "crimson",
        "red", "червоний", "червона", "червоне", "красный", "красная", "красное",
        "rot", "czerwony",
    ),
    "green": (
        "alpine green", "sage green", "forest green", "olive green", "mint green",
        "emerald", "olive", "mint",
        "green", "зелений", "зелена", "зелене", "зеленый", "зеленая", "зеленое",
        "grün", "gruen", "zielony",
    ),
    "yellow": (
        "yellow", "жовтий", "жовта", "желтый", "желтая", "gelb", "żółty", "zolty",
    ),
    "orange": (
        "coral orange", "sunset orange", "titanium orange",
        "orange", "помаранчевий", "оранжевий", "оранжевый", "pomarańczowy",
    ),
    "purple": (
        "deep purple", "lavender", "violet", "lilac",
        "purple", "фіолетовий", "фиолетовый", "бузковий", "сиреневый", "lila", "fioletowy",
    ),
    "pink": (
        "rose pink", "blush pink",
        "pink", "рожевий", "рожева", "розовый", "розовая", "rosa", "różowy", "rozowy",
    ),
}

# Flattened longest-first list of (alias, canonical_color) so "rose gold" masks before "gold".
_COLOR_ALIASES: list[tuple[str, str]] = sorted(
    ((alias, canon) for canon, aliases in COLOR_GROUPS.items() for alias in aliases),
    key=lambda kv: -len(kv[0]),
)

_BRAND_COLOR_MASK_RE = re.compile(
    r"\b(?:black\s*(?:&|\+|and)\s*decker|greenworks)\b", re.I
)

_SLASH_STORAGE_RE = re.compile(
    r"(?<![\w.])(\d{1,2})\s*(?:gb|гб|go)?\s*/\s*(\d{2,4})\s*(gb|гб|go|tb|тб)?(?![\w])", re.I
)
_EXPLICIT_STORAGE_RE = re.compile(
    r"(?<![\w.])(\d{1,4})\s*(gb|гб|go|tb|тб)(?![\w])", re.I
)
_RAM_NEAR_RE = re.compile(
    r"\b(?:ram|озп|озу|оператив\w*|arbeitsspeicher|memory|ddr\d|lpddr\d|-bit|bit)\b", re.I
)
_BARE_STORAGE_RE = re.compile(r"(?<![\w./-])(64|128|256|512|1024|2048)(?![\w./-])")

_SOLO_RE = re.compile(
    r"\b(?:solo|body\s+only|bare\s+tool|tool\s+only|unit\s+only|каркас|"
    r"without\s+battery|excl\.?\s*battery|no\s+battery|"
    r"без\s+акб|без\s+акумулятор[ау]?|без\s+аккумулятор[ау]?|ohne\s+akku)\b",
    re.I,
)
_WEIGHT_NEAR_RE = re.compile(
    r"\b(?:weight|вага|вес|gewicht|mass|маса|масса|waga)\b", re.I
)
_EXCL_BATTERY_RE = re.compile(
    r"\b(?:without\s+battery|excl\.?\s*battery|без\s+акумулятор[ау]?|без\s+аккумулятор[ау]?|ohne\s+akku)\b",
    re.I,
)
_KIT_PACK_RE = re.compile(
    r"(?:\b\d+\s*[xх×]\s*\d+(?:[.,]\d+)?\s*(?:ah|а·г|аг|ач)\b|"
    r"\+\s*\d+\s*(?:акб|акумулятор\w*|аккумулятор\w*|batter(?:y|ies)|akku))",
    re.I,
)
_KIT_WORD_RE = re.compile(r"\b(?:combo\s+kit|with\s+battery|з\s+акб|с\s+акб|incl\.?\s*battery|kit|набір|набор)\b", re.I)
_LBOXX_RE = re.compile(r"\bl[-\s]?boxx\b", re.I)
_CARTON_RE = re.compile(r"\b(?:cardboard\s+box|in\s+carton|im\s+karton|в\s+картоні|картонна\s+коробка|в\s+картоне)\b", re.I)

_AH_RE = re.compile(r"(?<![\w.,])(\d{1,2}(?:[.,]\d)?)\s*(?:ah|а·г|аг|ач)(?![\w])", re.I)

_REGION_PAREN_RE = re.compile(r"\(\s*(eu|us|uk|jp|cn|hk|in|ua|global)\s*\)", re.I)
_REGION_VER_RE = re.compile(r"\b(eu|us|uk|jp|cn|hk|ua|global)\s+(?:version|edition|region|model)\b", re.I)
_APPLE_REGION_MAP: dict[str, str] = {
    "LL/A": "us", "KH/A": "kr", "J/A": "jp", "CH/A": "cn", "ZA/A": "hk", "ZP/A": "hk",
    "B/A": "uk", "HN/A": "in", "ZD/A": "eu", "FD/A": "eu", "D/A": "eu", "F/A": "eu",
    "IP/A": "eu", "PL/A": "eu", "CZ/A": "eu", "HU/A": "eu", "RO/A": "eu", "SE/A": "eu",
    "GR/A": "eu", "SL/A": "eu", "SO/A": "eu", "PM/A": "eu", "RM/A": "eu", "Q/A": "eu",
    "QL/A": "eu", "QM/A": "eu", "FN/A": "eu", "Y/A": "eu", "T/A": "eu", "TX/A": "eu",
    "TY/A": "eu", "TZ/A": "eu", "E/A": "eu",
}
_APPLE_REGION_RE = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in _APPLE_REGION_MAP) + r")\b", re.I
)

_VERDICT_MULT: dict[AxisVerdict, float] = {
    "exact": 1.0,
    "multi": 1.0,
    "absent": 0.95,
    "conflict_body": 0.85,
    "conflict_head": 0.75,
}


def canonicalize_variant(axis: str, raw: str) -> str | None:
    s = raw.strip().lower()
    if not s:
        return None
    if axis == "color":
        for alias, canon in _COLOR_ALIASES:
            if s == alias:
                return canon
        for alias, canon in _COLOR_ALIASES:
            if re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", s):
                return canon
        return None
    if axis == "storage_gb":
        m = re.match(r"^(\d+(?:[.,]\d+)?)\s*(gb|гб|go|tb|тб)?$", s)
        if not m:
            return None
        num = float(m.group(1).replace(",", "."))
        unit = m.group(2) or "gb"
        if unit in ("tb", "тб"):
            num *= 1024
        gb = int(round(num))
        return str(gb) if gb in VALID_STORAGE_GB else None
    if axis == "kit":
        if _LBOXX_RE.search(s):
            return "l-boxx"
        if _CARTON_RE.search(s):
            return "carton"
        if _SOLO_RE.search(s):
            return "solo"
        if _KIT_PACK_RE.search(s) or _KIT_WORD_RE.search(s):
            return "kit"
        return None
    if axis == "battery_capacity_ah":
        m = re.match(r"^(\d+(?:[.,]\d+)?)\s*(?:ah|а·г|аг|ач)?$", s)
        if not m:
            return None
        val = float(m.group(1).replace(",", "."))
        return f"{val:g}" if 0.5 <= val <= 20.0 else None
    if axis == "region":
        up = s.upper()
        if up in _APPLE_REGION_MAP:
            return _APPLE_REGION_MAP[up]
        s_clean = s.strip("() ")
        if s_clean in ("eu", "us", "uk", "jp", "cn", "hk", "in", "ua", "global"):
            return s_clean
        return None
    return s


def _mask_text(text: str, exclude_model: str | None = None, exclude_brand: str | None = None) -> str:
    t = text
    t = _BRAND_COLOR_MASK_RE.sub(" ", t)
    if exclude_brand:
        t = re.sub(re.escape(exclude_brand), " ", t, flags=re.I)
    if exclude_model:
        t = re.sub(re.escape(exclude_model), " ", t, flags=re.I)
    return t


def _extract_colors(text: str) -> set[str]:
    low = text.lower()
    found: set[str] = set()
    for alias, canon in _COLOR_ALIASES:
        pat = re.compile(rf"(?<!\w){re.escape(alias)}(?!\w)")
        if pat.search(low):
            found.add(canon)
            # Mask matched span so "rose gold" does not also emit "gold".
            low = pat.sub(" ", low)
    return found


def _extract_storage(text: str, allow_bare: bool) -> set[str]:
    found: set[str] = set()
    # 1. RAM/Storage slash pairs first (e.g. "16/512 GB" -> 512, not 16/32)
    masked = text
    for m in _SLASH_STORAGE_RE.finditer(text):
        right = int(m.group(2))
        unit = (m.group(3) or "gb").lower()
        if unit in ("tb", "тб"):
            right *= 1024
        if right in VALID_STORAGE_GB:
            found.add(str(right))
        masked = masked[:m.start()] + (" " * (m.end() - m.start())) + masked[m.end():]
    # 2. Explicit GB/ГБ/Go/TB/ТБ
    for m in _EXPLICIT_STORAGE_RE.finditer(masked):
        ctx_start = max(0, m.start() - 20)
        ctx_end = min(len(masked), m.end() + 20)
        ctx = masked[ctx_start:ctx_end]
        num = int(m.group(1))
        unit = m.group(2).lower()
        if unit in ("tb", "тб"):
            num *= 1024
        if num in VALID_STORAGE_GB:
            # Skip obvious RAM mentions when near RAM keyword and small value
            if num <= 64 and _RAM_NEAR_RE.search(ctx):
                continue
            found.add(str(num))
    # 3. Bare storage numbers only when requested
    if allow_bare:
        for m in _BARE_STORAGE_RE.finditer(masked):
            found.add(m.group(1))
    return found


def _extract_kit(text: str) -> set[str]:
    found: set[str] = set()
    if _LBOXX_RE.search(text):
        found.add("l-boxx")
    if _CARTON_RE.search(text):
        found.add("carton")
    if _KIT_PACK_RE.search(text) or _KIT_WORD_RE.search(text):
        found.add("kit")
    for m in _SOLO_RE.finditer(text):
        span_txt = m.group(0)
        if _EXCL_BATTERY_RE.search(span_txt):
            # Ignore "excl. battery" / "without battery" if near weight/mass on the same line
            line_start = text.rfind("\n", 0, m.start()) + 1
            line_end = text.find("\n", m.end())
            if line_end == -1:
                line_end = len(text)
            win_start = max(line_start, m.start() - 25)
            win_end = min(line_end, m.end() + 25)
            if _WEIGHT_NEAR_RE.search(text[win_start:win_end]):
                continue
        found.add("solo")
    return found


def _extract_ah(text: str) -> set[str]:
    found: set[str] = set()
    for m in _AH_RE.finditer(text):
        try:
            val = float(m.group(1).replace(",", "."))
        except ValueError:
            continue
        if 0.5 <= val <= 20.0:
            found.add(f"{val:g}")
    return found


def _extract_region(text: str) -> set[str]:
    found: set[str] = set()
    for m in _REGION_PAREN_RE.finditer(text):
        found.add(m.group(1).lower())
    for m in _REGION_VER_RE.finditer(text):
        found.add(m.group(1).lower())
    for m in _APPLE_REGION_RE.finditer(text):
        mapped = _APPLE_REGION_MAP.get(m.group(1).upper())
        if mapped:
            found.add(mapped)
    return found


def extract_axis_values(
    axis: str,
    text: str,
    *,
    exclude_model: str | None = None,
    exclude_brand: str | None = None,
    allow_bare_storage: bool = False,
) -> set[str]:
    if not text:
        return set()
    if axis == "color":
        return _extract_colors(_mask_text(text, exclude_model=exclude_model, exclude_brand=exclude_brand))
    if axis == "storage_gb":
        return _extract_storage(_mask_text(text, exclude_model=exclude_model), allow_bare=allow_bare_storage)
    if axis == "kit":
        return _extract_kit(text)
    if axis == "battery_capacity_ah":
        return _extract_ah(text)
    if axis == "region":
        return _extract_region(text)
    return set()


def _extract_html_title(html: str | None) -> str:
    if not html:
        return ""
    m = HTML_TITLE_RE.search(html)
    return re.sub(r"\s+", " ", m.group(1)).strip() if m else ""


def _classify_zone(axis: str, target: str, vals: set[str], is_head: bool) -> AxisVerdict | None:
    if not vals:
        return None
    if axis == "kit" and target == "l-boxx":
        # "l-boxx" conflicts only with cardboard/carton, never with "solo"
        if "l-boxx" in vals:
            return "multi" if "carton" in vals else "exact"
        if "carton" in vals:
            return "conflict_head" if is_head else "conflict_body"
        return None
    if target in vals:
        return "exact" if len(vals) == 1 else "multi"
    return "conflict_head" if is_head else "conflict_body"


def evaluate_variant_axes(
    page: Page,
    anchor: Anchor,
    title: str = "",
    tier: str = "C",
) -> tuple[bool, dict[str, AxisVerdict], float, list[str]]:
    if not anchor.variant_axes:
        return True, {}, 1.0, []

    first_line = page.text.split("\n", 1)[0] if page.text else ""
    html_title = _extract_html_title(page.html)
    title_zone = "\n".join(part for part in (title, html_title, first_line) if part)
    head_zone = title_zone + "\n" + (page.text[:600] if page.text else "")
    body_zone = page.text or ""

    verdicts: dict[str, AxisVerdict] = {}
    reasons: list[str] = []
    is_tier_a_pdf = tier == "A" and "pdf" in (page.mime or "").lower()

    for axis, raw_target in anchor.variant_axes.items():
        if not raw_target:
            continue
        target = canonicalize_variant(axis, raw_target) or raw_target.strip().lower()

        t_vals = extract_axis_values(
            axis, title_zone, exclude_model=anchor.model, exclude_brand=anchor.brand,
            allow_bare_storage=(axis == "storage_gb"),
        )
        v = _classify_zone(axis, target, t_vals, is_head=True)

        if v is None:
            h_vals = extract_axis_values(
                axis, head_zone, exclude_model=anchor.model, exclude_brand=anchor.brand,
                allow_bare_storage=(axis == "storage_gb"),
            )
            v = _classify_zone(axis, target, h_vals, is_head=True)
        else:
            h_vals = t_vals

        if v is None and axis == "battery_capacity_ah":
            kit_head = extract_axis_values("kit", head_zone)
            if "solo" in kit_head and not h_vals:
                v = "conflict_head"
                reasons.append(f"axis {axis}: head says solo without Ah (expected {target})")

        if v is None:
            b_vals = extract_axis_values(
                axis, body_zone, exclude_model=anchor.model, exclude_brand=anchor.brand,
                allow_bare_storage=False,
            )
            v = _classify_zone(axis, target, b_vals, is_head=False)
            if v in ("conflict_body",):
                reasons.append(f"axis {axis}: body has {sorted(b_vals)} (expected {target})")
        elif v == "conflict_head" and not any(r.startswith(f"axis {axis}:") for r in reasons):
            reasons.append(f"axis {axis}: head has {sorted(h_vals)} (expected {target})")

        if v is None:
            v = "absent"

        verdicts[axis] = v

    if not verdicts:
        return True, {}, 1.0, []

    mults = [
        1.0 if (ver == "absent" and is_tier_a_pdf) else _VERDICT_MULT[ver]
        for ver in verdicts.values()
    ]
    score_mult = min(mults)
    variant_ok = all(ver == "exact" for ver in verdicts.values())
    return variant_ok, verdicts, score_mult, reasons


def variant_field_allowed(spec_key: str, match: EntityMatch, anchor: Anchor) -> bool:
    if not anchor.variant_axes:
        return True
    if any(v in ("conflict_head", "conflict_body") for v in match.axes_verdict.values()):
        return False
    ax = FIELD_TO_AXIS.get(spec_key)
    if ax is not None and ax in anchor.variant_axes:
        return match.axes_verdict.get(ax) == "exact"
    return match.variant_ok


def codes_in(text: str) -> set[str]:
    return {normalize_model(c) for c in CODE_RE.findall(text.upper()) if len(c) >= 4}


def sibling_of(target_norm: str, code: str) -> bool:
    """A code that is a strict prefix/superstring of the target (GSR12V35 vs GSR12V35FC) or differs by one char."""
    if code == target_norm:
        return False
    if target_norm.startswith(code) and len(target_norm) - len(code) <= 3:
        return True
    if code.startswith(target_norm) and len(code) - len(target_norm) <= 3:
        return True
    return len(code) == len(target_norm) and sum(a != b for a, b in zip(code, target_norm)) == 1


def flat(s: str) -> str:
    return re.sub(r"[\s\-_/.]", "", s.upper())


def model_presence(text_upper: str, tn: str) -> tuple[int, set[str]]:
    """(exact occurrences of the target code, sibling codes that occur on their own, not merely as part of the target)."""
    if not tn:
        return 0, set()
    fl = flat(text_upper)
    n_target = fl.count(tn)
    sibs = set()
    for c in codes_in(text_upper):
        if not sibling_of(tn, c):
            continue
        n_c = fl.count(c)
        # prefix sibling (GSR12V35 inside GSR12V35FC): real only if it occurs more often than the target
        if tn.startswith(c) and n_c > n_target:
            sibs.add(c)
        elif c.startswith(tn):          # superstring sibling (GSR12V35FCPLUS) always counts, and steals target occurrences
            sibs.add(c)
            n_target -= n_c
        elif not tn.startswith(c):      # one-char-different code
            sibs.add(c)
    return max(0, n_target), sibs


def entity_match(page: Page, anchor: Anchor, page_ids: Identifiers, title: str = "", tier: str = "C") -> EntityMatch:
    """Score in [0,1]. Identifier match dominates; otherwise model string match with sibling penalty; variant axes checked separately."""
    head = (title + "\n" + page.text[:600]).upper()
    body = page.text.upper()
    tn = anchor.model_normalized or ""
    # identifier evidence
    if anchor.identifiers.gtins and set(anchor.identifiers.gtins) & set(page_ids.gtins):
        score, reason = 1.0, "gtin match"
    elif anchor.identifiers.mpn and page_ids.mpn and normalize_model(anchor.identifiers.mpn) == normalize_model(page_ids.mpn):
        score, reason = 1.0, "mpn match"
    else:
        n_head, sibs_head = model_presence(head, tn)
        n_body, sibs_body = model_presence(body, tn)
        if n_head and not sibs_head:
            score, reason = 0.9, "exact model in title/head"
        elif n_head and sibs_head:
            score, reason = 0.6, f"model in head but sibling codes present: {sorted(sibs_head)[:3]}"
        elif n_body and not sibs_head:
            score, reason = 0.7, "exact model in body"
        elif sibs_head or sibs_body:
            score, reason = 0.15, "only sibling model present"
        else:
            fz = fuzz.token_set_ratio((anchor.model or "").upper(), head[:300]) / 100
            score, reason = max(0.0, fz - 0.4), f"fuzzy {fz:.2f}"
        if anchor.brand and anchor.brand.upper() not in body and tier != "A":
            score *= 0.7
            reason += "; brand absent"
    variant_ok, verdicts, score_mult, axis_reasons = evaluate_variant_axes(page, anchor, title=title, tier=tier)
    score *= score_mult
    if axis_reasons:
        reason = f"{reason}; {'; '.join(axis_reasons)}"
    return EntityMatch(
        score=round(score, 3),
        variant_ok=variant_ok,
        axes_verdict=verdicts,
        reason=reason,
        identifiers_found=page_ids,
    )
