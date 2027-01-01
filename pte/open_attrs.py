"""Open-attribute discovery, key canonicalization, dimension inference, and cross-page clustering.

Discovers product attributes beyond the static YAML ontology by:
1. Mapping multilingual engineering keys (EN/UK/RU/DE) to universal canonical names.
2. Translating unknown key tokens into ASCII English approximations for fuzzy matching.
3. Inferring physical dimensions from canonical units (and unit hints inside key names).
4. Clustering semantically equivalent keys across pages with RapidFuzz while enforcing
   same-URL cannot-link, polar-antonym separation, and physical-dimension homonym splitting.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from rapidfuzz import fuzz

from .guard import grounded
from .normalize import (
    BOOL_FALSE,
    BOOL_TRUE,
    NUM_RE,
    UNIT_TABLE,
    canonical_string,
    nfkc,
    parse_number,
)
from .ontology import (
    IDENTITY_STOP_KEYS,
    UI_AND_BOILERPLATE_STOP_KEYS,
    AttrSpec,
    normalize_extra_key,
)

PhysicalDimension = Literal[
    "mass",
    "length",
    "voltage",
    "current",
    "charge",
    "resistance",
    "power",
    "energy",
    "memory",
    "frequency",
    "rotational_speed",
    "data_rate",
    "torque",
    "pressure",
    "temperature",
    "sound",
    "speed",
    "flow_rate",
    "time",
    "volume",
    "force",
    "luminance",
    "optics",
    "dimensionless",
]

ALL_DIMENSIONS: tuple[PhysicalDimension, ...] = (
    "mass",
    "length",
    "voltage",
    "current",
    "charge",
    "resistance",
    "power",
    "energy",
    "memory",
    "frequency",
    "rotational_speed",
    "data_rate",
    "torque",
    "pressure",
    "temperature",
    "sound",
    "speed",
    "flow_rate",
    "time",
    "volume",
    "force",
    "luminance",
    "optics",
    "dimensionless",
)

UNIT_DIMENSION: dict[str, PhysicalDimension] = {
    # mass
    "g": "mass",
    # length
    "mm": "length",
    "in": "length",
    # electrical
    "V": "voltage",
    "A": "current",
    "Ah": "charge",
    "mAh": "charge",
    "ohm": "resistance",
    "W": "power",
    "Wh": "energy",
    # memory / bus
    "GB": "memory",
    "TB": "memory",
    "bit": "memory",
    # frequency / clock
    "Hz": "frequency",
    "MT/s": "frequency",
    # rotational speed
    "rpm": "rotational_speed",
    # data rate
    "Mbps": "data_rate",
    "GB/s": "data_rate",
    "GT/s": "data_rate",
    # mechanics
    "Nm": "torque",
    "kN": "force",
    "bar": "pressure",
    "mm/s": "speed",
    # thermal & sound
    "°C": "temperature",
    "dB": "sound",
    # flow & volume
    "L/min": "flow_rate",
    "L": "volume",
    # time
    "months": "time",
    "h": "time",
    "ms": "time",
    # light & optics
    "nits": "luminance",
    "lm": "luminance",
    "MP": "optics",
    "fps": "optics",
    # dimensionless
    "%": "dimensionless",
}

# Canonical key -> multilingual synonym phrases (EN/UK/RU/DE).
UNIVERSAL_KEY_SYNONYMS: dict[str, tuple[str, ...]] = {
    "weight": ("weight", "net weight", "product weight", "вага", "вес", "gewicht", "masse", "masa"),
    "dimensions": ("dimensions", "overall dimensions", "size", "габарити", "розміри", "размеры", "abmessungen", "maße"),
    "length": ("length", "overall length", "total length", "довжина", "длина", "länge", "gesamtlänge"),
    "width": ("width", "overall width", "breadth", "ширина", "breite", "gesamtbreite"),
    "height": ("height", "overall height", "висота", "высота", "höhe", "gesamthöhe"),
    "thickness": ("thickness", "depth", "товщина", "толщина", "dicke", "tiefe"),
    "diameter": ("diameter", "nominal diameter", "діаметр", "диаметр", "durchmesser"),
    "bore_diameter": ("bore diameter", "inner diameter", "inside diameter", "internal diameter", "внутрішній діаметр", "внутренний диаметр", "bohrungsdurchmesser", "innendurchmesser"),
    "outer_diameter": ("outer diameter", "outside diameter", "external diameter", "зовнішній діаметр", "наружный диаметр", "außendurchmesser"),
    "pitch": ("pitch", "step", "lead", "крок", "шаг", "steigung", "teilung"),
    "thread_size": ("thread size", "thread", "різьба", "резьба", "gewinde"),
    "cable_length": ("cable length", "cord length", "довжина кабелю", "длина кабеля", "kabellänge"),
    "voltage": ("voltage", "nominal voltage", "battery voltage", "напруга", "напряжение", "spannung", "nennspannung"),
    "supply_voltage": ("supply voltage", "operating voltage", "mains voltage", "напруга живлення", "напряжение питания", "versorgungsspannung", "betriebsspannung"),
    "input_voltage": ("input voltage", "вхідна напруга", "входное напряжение", "eingangsspannung"),
    "output_voltage": ("output voltage", "вихідна напруга", "выходное напряжение", "ausgangsspannung"),
    "current": ("current", "electric current", "струм", "ток", "strom", "stromstärke"),
    "rated_current": ("rated current", "nominal current", "max current", "номінальний струм", "номинальный ток", "nennstrom"),
    "power": ("power", "power consumption", "rated power", "tdp", "total graphics power", "tgp", "потужність", "споживана потужність", "мощность", "leistung", "leistungsaufnahme"),
    "energy": ("energy", "energy consumption", "енергія", "енергоспоживання", "энергия", "energie", "energieverbrauch"),
    "battery_capacity": ("battery capacity", "ємність акумулятора", "емкость аккумулятора", "akkukapazität"),
    "resistance": ("resistance", "dc resistance", "опір", "сопротивление", "widerstand"),
    "impedance": ("impedance", "nominal impedance", "імпеданс", "импеданс", "impedanz"),
    "efficiency": ("efficiency", "power efficiency", "ккд", "ефективність", "кпд", "wirkungsgrad", "effizienz"),
    "energy_class": ("energy class", "energy efficiency class", "клас енергоефективності", "класс энергоэффективности", "energieeffizienzklasse"),
    "frequency": ("frequency", "operating frequency", "частота", "frequenz"),
    "base_clock": ("base clock", "base frequency", "базова частота", "базовая частота", "basistakt"),
    "boost_clock": ("boost clock", "boost frequency", "max boost clock", "turbo clock", "частота boost", "максимальная частота", "boost-takt", "turbotakt"),
    "speed": ("speed", "travel speed", "max speed", "швидкість", "скорость", "geschwindigkeit"),
    "rpm": ("rpm", "rotational speed", "rotation speed", "no-load speed", "оберти", "частота обертання", "обороты", "drehzahl"),
    "limiting_speed": ("limiting speed", "max limiting speed", "гранична частота обертання", "предельная частота вращения", "grenzdrehzahl"),
    "reference_speed": ("reference speed", "номінальна частота обертання", "номинальная частота вращения", "bezugsdrehzahl"),
    "torque": ("torque", "max torque", "maximum torque", "крутний момент", "крутящий момент", "drehmoment"),
    "dynamic_load": ("basic dynamic load rating", "dynamic load rating", "dynamic load", "динамічне навантаження", "динамическая нагрузка", "dynamische tragzahl"),
    "static_load": ("basic static load rating", "static load rating", "static load", "статичне навантаження", "статическая нагрузка", "statische tragzahl"),
    "fatigue_load": ("fatigue load limit", "fatigue load", "границя втомного навантаження", "предел усталостной нагрузки", "ermüdungsgrenzbelastung"),
    "pressure": ("pressure", "pump pressure", "operating pressure", "max pressure", "тиск", "тиск помпи", "давление", "druck", "pumpendruck"),
    "flow_rate": ("flow rate", "water flow", "airflow", "air flow", "витрата", "продуктивність", "потік", "расход", "durchfluss", "fördermenge"),
    "capacity": ("capacity", "volume", "об'єм", "ємність", "объем", "емкость", "kapazität", "volumen"),
    "water_tank_capacity": ("water tank capacity", "water container capacity", "water reservoir capacity", "об'єм резервуара для води", "резервуар для води", "объем резервуара для воды", "fassungsvermögen wassertank", "wassertank"),
    "bean_container_capacity": ("bean container capacity", "beans container capacity", "coffee bean hopper capacity", "ємність контейнера для зерен", "контейнер для зерен", "bohnenbehälter"),
    "memory": ("memory", "standard memory config", "vram", "video memory", "memory size", "обсяг пам'яті", "объем памяти", "пам'ять", "speichergröße", "videospeicher"),
    "memory_type": ("memory type", "type of memory", "тип пам'яті", "тип памяти", "speichertyp"),
    "memory_bus": ("memory interface width", "memory bus width", "bus width", "memory bus", "розрядність шини пам'яті", "шина пам'яті", "разрядность шины памяти", "speicheranbindung", "speicherbus"),
    "memory_bandwidth": ("memory bandwidth", "bandwidth", "пропускна здатність пам'яті", "пропускная способность", "speicherbandbreite"),
    "data_rate": ("memory speed", "data rate", "transfer rate", "effective clock", "швидкість передачі даних", "скорость передачи данных", "datenrate"),
    "latency": ("latency", "cas latency", "response time", "затримка", "час відгуку", "задержка", "latenz", "reaktionszeit"),
    "cores": ("cores", "core count", "cuda cores", "shaders", "stream processors", "shading units", "кількість ядер", "ядра", "количество ядер", "kerne", "shader-einheiten"),
    "channels": ("channels", "number of channels", "channel count", "кількість каналів", "количество каналов", "kanäle"),
    "pins": ("pins", "pin count", "number of pins", "кількість контактів", "контакти", "количество контактов", "kontakte", "polzahl"),
    "interface": ("interface", "bus interface", "connection interface", "інтерфейс", "интерфейс", "schnittstelle"),
    "connector": ("connector", "connector type", "power connector", "роз'єм", "конектор", "разъем", "anschluss", "steckverbinder"),
    "protocol": ("protocol", "supported protocol", "протокол", "protokoll"),
    "form_factor": ("form factor", "форм-фактор", "форм фактор", "bauform", "formfaktor"),
    "architecture": ("architecture", "gpu architecture", "microarchitecture", "архітектура", "архитектура", "architektur"),
    "resolution": ("resolution", "display resolution", "max resolution", "роздільна здатність", "разрешение", "auflösung"),
    "refresh_rate": ("refresh rate", "частота оновлення", "частота обновления", "bildwiederholrate"),
    "luminance": ("luminance", "brightness", "luminous flux", "яскравість", "світловий потік", "яркость", "helligkeit", "lichtstrom"),
    "material": ("material", "housing material", "body material", "матеріал", "материал", "werkstoff"),
    "seal_type": ("seal type", "sealing", "closure type", "тип ущільнення", "ущільнення", "тип уплотнения", "dichtung", "dichtungsart"),
    "radial_clearance": ("radial internal clearance", "radial clearance", "internal clearance", "радіальний зазор", "радиальный зазор", "lagerluft", "radialluft"),
    "operating_temperature": ("operating temperature", "temperature range", "робоча температура", "рабочая температура", "betriebstemperatur"),
    "min_operating_temperature": ("min operating temperature", "minimum operating temperature", "lower operating temperature", "мін робоча температура", "минимальная температура", "min betriebstemperatur"),
    "max_operating_temperature": ("max operating temperature", "maximum operating temperature", "upper operating temperature", "макс робоча температура", "максимальная температура", "max betriebstemperatur"),
    "noise_level": ("noise level", "sound level", "acoustic noise", "рівень шуму", "уровень шума", "geräuschpegel", "lautstärke"),
    "cooling": ("cooling", "cooling type", "cooling system", "охолодження", "система охолодження", "охлаждение", "kühlung"),
    "mounting_type": ("mounting type", "mounting", "тип кріплення", "кріплення", "тип крепления", "montageart", "befestigung"),
    "ip_rating": ("ip rating", "ingress protection", "protection class", "клас захисту", "ступінь захисту", "степень защиты", "schutzart"),
    "standard": ("standard", "standards", "compliance", "стандарт", "стандарти", "norm"),
    "certification": ("certification", "certifications", "certificate", "сертифікація", "сертифікат", "сертификация", "zertifizierung"),
    "warranty": ("warranty", "manufacturer warranty", "гарантія", "гарантия", "garantie", "gewährleistung"),
}

# Build longest-first normalized synonym index for universal keys
_UNIVERSAL_SYNONYM_INDEX: list[tuple[str, str]] = sorted(
    (
        (re.sub(r"[^\w]+", "_", nfkc(syn).casefold()).strip("_"), canon)
        for canon, syns in UNIVERSAL_KEY_SYNONYMS.items()
        for syn in (canon,) + syns
    ),
    key=lambda pair: (-len(pair[0]), pair[1]),
)
_UNIVERSAL_SYNONYM_MAP: dict[str, str] = {}
for _norm_syn, _canon_key in _UNIVERSAL_SYNONYM_INDEX:
    _UNIVERSAL_SYNONYM_MAP.setdefault(_norm_syn, _canon_key)

# Token-level gloss map (UK/RU/DE -> ASCII English) for unknown keys.
_TOKEN_GLOSS_MAP: dict[str, str] = {
    # common descriptors
    "тип": "type", "art": "type",
    "клас": "class", "класс": "class", "klasse": "class",
    "кількість": "count", "количество": "count", "anzahl": "count",
    "макс": "max", "максимальна": "max", "максимальний": "max", "максимальная": "max", "максимальный": "max",
    "мін": "min", "мінімальна": "min", "мінімальний": "min", "минимальная": "min", "минимальный": "min",
    "номінальна": "rated", "номінальний": "rated", "номинальная": "rated", "номинальный": "rated", "nenn": "rated",
    "робоча": "operating", "робочий": "operating", "рабочая": "operating", "betriebs": "operating",
    "вхідна": "input", "вхідний": "input", "входная": "input", "eingangs": "input",
    "вихідна": "output", "вихідний": "output", "выходная": "output", "ausgangs": "output",
    "внутрішній": "inner", "внутренний": "inner", "innen": "inner",
    "зовнішній": "outer", "наружный": "outer", "außen": "outer", "aussen": "outer",
    "гранична": "limiting", "предельная": "limiting", "grenz": "limiting",
    "динамічне": "dynamic", "динамічна": "dynamic", "динамическое": "dynamic", "dynamische": "dynamic",
    "статичне": "static", "статична": "static", "статическое": "static", "statische": "static",
    "втомне": "fatigue", "усталостной": "fatigue", "ermüdungs": "fatigue",
    # physical nouns
    "вага": "weight", "вес": "weight", "gewicht": "weight",
    "довжина": "length", "длина": "length", "länge": "length", "laenge": "length",
    "ширина": "width", "breite": "width",
    "висота": "height", "высота": "height", "höhe": "height", "hoehe": "height",
    "товщина": "thickness", "толщина": "thickness", "dicke": "thickness",
    "глибина": "depth", "глубина": "depth", "tiefe": "depth",
    "діаметр": "diameter", "диаметр": "diameter", "durchmesser": "diameter",
    "напруга": "voltage", "напряжение": "voltage", "spannung": "voltage",
    "струм": "current", "ток": "current", "strom": "current",
    "потужність": "power", "мощность": "power", "leistung": "power",
    "опір": "resistance", "сопротивление": "resistance", "widerstand": "resistance",
    "частота": "frequency", "frequenz": "frequency",
    "швидкість": "speed", "скорость": "speed", "geschwindigkeit": "speed",
    "обертання": "rotation", "вращения": "rotation", "drehzahl": "rpm",
    "момент": "torque", "drehmoment": "torque",
    "тиск": "pressure", "давление": "pressure", "druck": "pressure",
    "помпа": "pump", "помпи": "pump", "насоса": "pump", "pumpe": "pump",
    "обєм": "capacity", "обсяг": "capacity", "ємність": "capacity", "объем": "capacity", "емкость": "capacity", "kapazität": "capacity",
    "резервуар": "tank", "резервуара": "tank", "wassertank": "water_tank",
    "вода": "water", "води": "water", "воды": "water", "wasser": "water",
    "зерна": "beans", "зерен": "beans", "bohnen": "beans",
    "контейнер": "container", "контейнера": "container", "behälter": "container",
    "память": "memory", "памяті": "memory", "памяти": "memory", "speicher": "memory",
    "шина": "bus", "шини": "bus", "шины": "bus",
    "розрядність": "width", "разрядность": "width",
    "ядра": "cores", "ядер": "cores", "kerne": "cores",
    "ущільнення": "seal", "уплотнения": "seal", "dichtung": "seal",
    "зазор": "clearance", "радіальний": "radial", "радиальный": "radial", "lagerluft": "clearance",
    "навантаження": "load", "нагрузка": "load", "tragzahl": "load",
    "шум": "noise", "шуму": "noise", "шума": "noise", "geräusch": "noise",
    "рівень": "level", "уровень": "level", "pegel": "level",
    "матеріал": "material", "материал": "material", "werkstoff": "material",
    "колір": "color", "цвет": "color", "farbe": "color",
    "температура": "temperature", "temperatur": "temperature",
    "захист": "protection", "захисту": "protection", "защиты": "protection", "schutz": "protection",
    "кріплення": "mount", "крепления": "mount", "montage": "mount",
    "охолодження": "cooling", "охлаждение": "cooling", "kühlung": "cooling",
    "кабель": "cable", "кабелю": "cable", "кабеля": "cable", "kabel": "cable",
    "передача": "transfer", "передачі": "transfer", "передачи": "transfer",
    "зєднання": "connection", "підключення": "connection", "anschluss": "connector",
    "гарантія": "warranty", "гарантия": "warranty", "garantie": "warranty",
}

# Mutually exclusive antonym token groups that must NEVER merge together.
POLAR_ANTONYM_GROUPS: tuple[tuple[frozenset[str], ...], ...] = (
    (frozenset({"min", "minimum"}), frozenset({"max", "maximum"})),
    (frozenset({"inner", "bore", "inside", "internal"}), frozenset({"outer", "outside", "external"})),
    (frozenset({"input", "inlet"}), frozenset({"output", "outlet"})),
    (frozenset({"dynamic"}), frozenset({"static"}), frozenset({"fatigue"})),
    (frozenset({"base"}), frozenset({"boost", "turbo"})),
    (frozenset({"limiting"}), frozenset({"reference"})),
    (frozenset({"hard"}), frozenset({"soft"})),
    (frozenset({"read"}), frozenset({"write"})),
    (frozenset({"front"}), frozenset({"rear", "back"})),
    (frozenset({"x"}), frozenset({"y"}), frozenset({"z"})),
)

_KEY_UNIT_PARENS_RE = re.compile(r"[\(\[]\s*([^\)\]]{1,16}?)\s*[\)\]]\s*$")
_HYPHEN_NUM_UNIT_RE = re.compile(r"(?<=\d)-(?=[A-Za-zА-Яа-яЁёіІїЇєЄ])")
_ASCII_KEY_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_SPLIT_TOKEN_RE = re.compile(r"[^a-zA-Z0-9а-яА-ЯёЁіІїЇєЄäöüßÄÖÜ]+")
_DOMAIN_NOISE_RE = re.compile(r"^(?:www\.)+")
_TIER_RANK = {"A": 0, "B": 1, "C": 2, "D": 3}


@dataclass(frozen=True)
class OpenObservation:
    raw_key: str
    norm_key: str
    canon_key: str
    raw_value: str
    value: Any
    unit: str | None
    dimension: PhysicalDimension
    kind: str  # "number" | "bool" | "string"
    url: str
    domain: str
    tier: str
    extractor: str = "kv"
    span: str = ""
    lang: str = "en"
    is_universal: bool = False


@dataclass(frozen=True)
class OpenAttrCluster:
    canonical_key: str
    dimension: PhysicalDimension
    kind: str
    unit: str | None
    spec: AttrSpec
    observations: tuple[OpenObservation, ...]
    member_keys: tuple[str, ...]
    domains: tuple[str, ...]
    is_universal: bool = False


def unit_dimension(canonical_unit: str | None) -> PhysicalDimension:
    """Return the physical dimension for a canonical unit string."""
    if not canonical_unit:
        return "dimensionless"
    return UNIT_DIMENSION.get(canonical_unit, "dimensionless")


def extract_unit_from_key(raw_key: str) -> str | None:
    """Extract a canonical unit hint from a trailing parenthetical/bracketed suffix in *raw_key*.

    Examples:
        "Noise level (dB)" -> "dB"
        "Dynamic load [kN]" -> "kN"
        "Weight (kg)" -> "g"
    """
    if not raw_key or not isinstance(raw_key, str):
        return None
    s = nfkc(raw_key).strip()
    m = _KEY_UNIT_PARENS_RE.search(s)
    if not m:
        return None
    token = m.group(1).strip().casefold()
    if token in UNIT_TABLE:
        return UNIT_TABLE[token][0]
    return None


def translate_key_tokens(norm_key: str) -> str:
    """Translate known UK/RU/DE tokens in a normalized snake_case key to English ASCII."""
    if not norm_key:
        return ""
    tokens = [t for t in _SPLIT_TOKEN_RE.split(nfkc(norm_key).casefold()) if t]
    out: list[str] = []
    for tok in tokens:
        mapped = _TOKEN_GLOSS_MAP.get(tok)
        if mapped:
            out.append(mapped)
        elif tok.isascii():
            out.append(tok)
        else:
            out.append(tok)
    return "_".join(out)


def _key_tokens(key: str) -> set[str]:
    return {t for t in _SPLIT_TOKEN_RE.split(nfkc(key).casefold()) if t}


def has_polar_conflict(key_a: str, key_b: str) -> bool:
    """Return True if *key_a* and *key_b* contain mutually exclusive polar/axis tokens."""
    ta = _key_tokens(key_a)
    tb = _key_tokens(key_b)
    if not ta or not tb:
        return False
    for group in POLAR_ANTONYM_GROUPS:
        a_hits = {idx for idx, side in enumerate(group) if ta & side}
        b_hits = {idx for idx, side in enumerate(group) if tb & side}
        if a_hits and b_hits and a_hits.isdisjoint(b_hits):
            return True
    return False


def canonicalize_open_key(raw_key: str, norm_key: str | None = None) -> tuple[str, bool]:
    """Map an open attribute key to ``(canonical_key, is_universal)``.

    Exact/normalized match against ``UNIVERSAL_KEY_SYNONYMS`` takes priority; otherwise returns
    a token-glossed ASCII-friendly normalized key with ``is_universal=False``.
    """
    nk = norm_key or normalize_extra_key(raw_key)
    if not nk:
        return ("", False)
    if nk in _UNIVERSAL_SYNONYM_MAP:
        return (_UNIVERSAL_SYNONYM_MAP[nk], True)
    glossed = translate_key_tokens(nk)
    if glossed in _UNIVERSAL_SYNONYM_MAP:
        return (_UNIVERSAL_SYNONYM_MAP[glossed], True)
    return (glossed or nk, False)


def parse_open_value(
    raw_value: str,
    *,
    key_unit_hint: str | None = None,
) -> tuple[Any, str | None, PhysicalDimension, str] | None:
    """Parse an open attribute raw value into ``(value, canonical_unit, dimension, kind)``.

    Handles:
    - hyphenated numeric units: ``"512-bit" -> "512 bit"``, ``"288-pin" -> "288 pin"``
    - parenthetical key unit hints for bare numbers: ``"Noise level (dB)" + "72" -> (72.0, "dB", "sound", "number")``
    - booleans (when not a bare number paired with a unit hint)
    - fallback clean strings
    """
    if not isinstance(raw_value, str):
        return None
    cleaned = re.sub(r"\s+", " ", nfkc(raw_value)).strip()
    if not cleaned:
        return None

    # Normalize hyphenated numeric units like "512-bit" -> "512 bit", "288-pin" -> "288 pin"
    norm_text = _HYPHEN_NUM_UNIT_RE.sub(" ", cleaned)
    lower_text = norm_text.casefold()

    # Check bare numeric value first when we have a unit hint from the key
    if key_unit_hint:
        bare_num = parse_number(lower_text)
        if bare_num is not None:
            return (round(bare_num, 4), key_unit_hint, unit_dimension(key_unit_hint), "number")

    # Check boolean literals (avoid swallowing "0"/"1" if key implies a physical unit)
    c_str = canonical_string(norm_text)
    if c_str in BOOL_TRUE and not (key_unit_hint and c_str == "1"):
        return (True, None, "dimensionless", "bool")
    if c_str in BOOL_FALSE and not (key_unit_hint and c_str == "0"):
        return (False, None, "dimensionless", "bool")

    # Strict numeric + known unit match (value must be concise, not a prose sentence)
    if len(norm_text) <= 40:
        m = NUM_RE.match(lower_text)
        if m:
            num = parse_number(m.group(1))
            unit_tok = m.group(2).strip().rstrip(".")
            tail = lower_text[m.end():].strip()
            # Ensure the match covers the value (allow empty tail or bare slash)
            if num is not None and (not tail or tail in ("/", "approx", "approx.")):
                if unit_tok in UNIT_TABLE:
                    canon_unit, factor = UNIT_TABLE[unit_tok]
                    val = round(num * factor, 4)
                    return (val, canon_unit, unit_dimension(canon_unit), "number")
                if not unit_tok and key_unit_hint:
                    return (round(num, 4), key_unit_hint, unit_dimension(key_unit_hint), "number")
                if not unit_tok:
                    return (round(num, 4), None, "dimensionless", "number")

    return (norm_text, None, "dimensionless", "string")


def _obs_field(obs: Any, name: str, default: Any = None) -> Any:
    if isinstance(obs, Mapping):
        return obs.get(name, default)
    return getattr(obs, name, default)


def _normalize_domain(domain: str) -> str:
    return _DOMAIN_NOISE_RE.sub("", (domain or "").strip().casefold())


def _values_equivalent(a: OpenObservation, b: OpenObservation) -> bool:
    if a.kind == "number" and b.kind == "number":
        try:
            fa, fb = float(a.value), float(b.value)
        except (TypeError, ValueError):
            return False
        if fa == fb:
            return True
        tol = 0.03 * max(abs(fa), abs(fb))
        return abs(fa - fb) <= max(tol, 1e-9)
    if a.kind == "bool" and b.kind == "bool":
        return bool(a.value) is bool(b.value)
    return canonical_string(str(a.value)) == canonical_string(str(b.value))


def _same_url_conflict(bucket_a: list[OpenObservation], bucket_b: list[OpenObservation]) -> bool:
    """Guard 1: Cannot-link two buckets if they share a URL with non-equivalent values."""
    by_url_a: dict[str, list[OpenObservation]] = defaultdict(list)
    for o in bucket_a:
        if o.url:
            by_url_a[o.url].append(o)
    if not by_url_a:
        return False
    for o_b in bucket_b:
        if o_b.url in by_url_a:
            for o_a in by_url_a[o_b.url]:
                if not _values_equivalent(o_a, o_b):
                    return True
    return False


def _has_cross_domain_equiv_numbers(
    bucket_a: list[OpenObservation],
    bucket_b: list[OpenObservation],
) -> bool:
    """Return True if buckets have equivalent numeric values across >= 2 distinct domains.

    Ignores small dimensionless counters (< 100) to avoid accidental collisions like '2 fans' vs '2 slots'.
    """
    for oa in bucket_a:
        if oa.kind != "number":
            continue
        for ob in bucket_b:
            if ob.kind != "number":
                continue
            if oa.domain == ob.domain and oa.domain:
                continue
            if oa.dimension == "dimensionless" or ob.dimension == "dimensionless":
                if abs(float(oa.value)) < 100 or abs(float(ob.value)) < 100:
                    continue
            if _values_equivalent(oa, ob):
                return True
    return False


def _choose_canonical_key(obs_list: list[OpenObservation]) -> tuple[str, bool]:
    """Deterministically choose the best canonical key for a merged cluster.

    Priority:
    1. Universal key (``is_universal=True``)
    2. ASCII key from Tier A
    3. ASCII key from Tier B
    4. Most frequent ASCII key
    5. Lexicographically smallest key
    """
    universal_counts = Counter(o.canon_key for o in obs_list if o.is_universal and o.canon_key)
    if universal_counts:
        best_u = sorted(universal_counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        return (best_u, True)

    tier_a = Counter(o.canon_key for o in obs_list if o.tier == "A" and _ASCII_KEY_RE.match(o.canon_key))
    if tier_a:
        return (sorted(tier_a.items(), key=lambda kv: (-kv[1], kv[0]))[0][0], False)

    tier_b = Counter(o.canon_key for o in obs_list if o.tier == "B" and _ASCII_KEY_RE.match(o.canon_key))
    if tier_b:
        return (sorted(tier_b.items(), key=lambda kv: (-kv[1], kv[0]))[0][0], False)

    ascii_all = Counter(o.canon_key for o in obs_list if _ASCII_KEY_RE.match(o.canon_key))
    if ascii_all:
        return (sorted(ascii_all.items(), key=lambda kv: (-kv[1], kv[0]))[0][0], False)

    all_counts = Counter(o.canon_key for o in obs_list if o.canon_key)
    return (sorted(all_counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0], False)


def _should_merge_buckets(
    key_a: str,
    dim_a: PhysicalDimension,
    kind_a: str,
    obs_a: list[OpenObservation],
    key_b: str,
    dim_b: PhysicalDimension,
    kind_b: str,
    obs_b: list[OpenObservation],
) -> bool:
    if dim_a != dim_b or kind_a != kind_b:
        return False
    # Guard 1: Same-URL Cannot-Link
    if _same_url_conflict(obs_a, obs_b):
        return False
    # Guard 2: Polar antonym conflict
    if has_polar_conflict(key_a, key_b):
        return False

    label_a = key_a.replace("_", " ")
    label_b = key_b.replace("_", " ")
    sim = float(fuzz.token_set_ratio(label_a, label_b))

    if dim_a != "dimensionless":
        if sim >= 82.0:
            return True
        if sim >= 50.0 and _has_cross_domain_equiv_numbers(obs_a, obs_b):
            return True
        return False
    return sim >= 88.0


def cluster_open_attributes(
    raw_observations: Sequence[Any],
    *,
    section: str = "attributes",
) -> list[OpenAttrCluster]:
    """Filter, normalize, dimension-split, and cluster raw open-attribute observations."""
    buckets: dict[tuple[str, PhysicalDimension, str], list[OpenObservation]] = defaultdict(list)

    for raw_obs in raw_observations:
        raw_key = str(_obs_field(raw_obs, "raw_key", None) or _obs_field(raw_obs, "key", "") or "").strip()
        raw_val = str(_obs_field(raw_obs, "raw_value", None) or _obs_field(raw_obs, "value", "") or "").strip()
        url = str(_obs_field(raw_obs, "url", "") or "").strip()
        domain = _normalize_domain(str(_obs_field(raw_obs, "domain", "") or ""))
        tier = str(_obs_field(raw_obs, "tier", "C") or "C").strip().upper()
        extractor = str(_obs_field(raw_obs, "extractor", "kv") or "kv").strip()
        span = str(_obs_field(raw_obs, "span", "") or "")
        lang = str(_obs_field(raw_obs, "lang", "en") or "en").strip()

        if not raw_key or not raw_val:
            continue
        norm_key = normalize_extra_key(raw_key)
        if not norm_key:
            continue
        if norm_key in IDENTITY_STOP_KEYS or norm_key in UI_AND_BOILERPLATE_STOP_KEYS:
            continue
        if span and not grounded(raw_val, span):
            continue

        hint_unit = extract_unit_from_key(raw_key)
        parsed = parse_open_value(raw_val, key_unit_hint=hint_unit)
        if parsed is None:
            continue
        val, unit, dim, kind = parsed
        canon_key, is_universal = canonicalize_open_key(raw_key, norm_key=norm_key)
        if not canon_key or canon_key in IDENTITY_STOP_KEYS or canon_key in UI_AND_BOILERPLATE_STOP_KEYS:
            continue

        obs = OpenObservation(
            raw_key=raw_key,
            norm_key=norm_key,
            canon_key=canon_key,
            raw_value=raw_val,
            value=val,
            unit=unit,
            dimension=dim,
            kind=kind,
            url=url,
            domain=domain,
            tier=tier,
            extractor=extractor,
            span=span,
            lang=lang,
            is_universal=is_universal,
        )
        # Homonym split: separate buckets by (canon_key, dimension, kind)
        buckets[(canon_key, dim, kind)].append(obs)

    if not buckets:
        return []

    # Sort bucket keys deterministically before greedy union-find merging
    ordered_keys = sorted(
        buckets.keys(),
        key=lambda k: (
            0 if any(o.is_universal for o in buckets[k]) else 1,
            min((_TIER_RANK.get(o.tier, 9) for o in buckets[k]), default=9),
            -len(buckets[k]),
            k[0],
            k[1],
            k[2],
        ),
    )

    # Represent each merged cluster as a dict with rep metadata and observations
    clusters_raw: list[dict[str, Any]] = []
    for key, dim, kind in ordered_keys:
        obs_list = buckets[(key, dim, kind)]
        merged = False
        for cl in clusters_raw:
            if _should_merge_buckets(
                cl["rep_key"], cl["dimension"], cl["kind"], cl["observations"],
                key, dim, kind, obs_list,
            ):
                cl["observations"].extend(obs_list)
                cl["member_keys"].add(key)
                merged = True
                break
        if not merged:
            clusters_raw.append({
                "rep_key": key,
                "dimension": dim,
                "kind": kind,
                "observations": list(obs_list),
                "member_keys": {key},
            })

    # Choose canonical keys and resolve any remaining homonym name collisions across dimensions
    provisional: list[tuple[str, bool, dict[str, Any]]] = []
    name_counts: Counter[str] = Counter()
    for cl in clusters_raw:
        canon_key, is_univ = _choose_canonical_key(cl["observations"])
        provisional.append((canon_key, is_univ, cl))
        name_counts[canon_key] += 1

    results: list[OpenAttrCluster] = []
    used_names: set[str] = set()
    for canon_key, is_univ, cl in provisional:
        obs_list: list[OpenObservation] = cl["observations"]
        dim: PhysicalDimension = cl["dimension"]
        kind: str = cl["kind"]
        unit_counter = Counter(o.unit for o in obs_list if o.unit)
        unit = unit_counter.most_common(1)[0][0] if unit_counter else None

        final_key = canon_key
        if name_counts[canon_key] > 1:
            suffix = (unit.lower().replace("/", "_per_").replace("°", "") if unit else dim)
            candidate = f"{canon_key}_{suffix}"
            if candidate in used_names:
                candidate = f"{canon_key}_{dim}_{kind}"
            final_key = candidate
        used_names.add(final_key)

        syns_set: set[str] = set()
        for o in obs_list:
            syns_set.add(o.raw_key.strip())
            syns_set.add(o.norm_key.replace("_", " "))
            syns_set.add(o.canon_key.replace("_", " "))
        for mk in cl["member_keys"]:
            syns_set.add(mk.replace("_", " "))
        syns_set.discard("")
        synonyms = tuple(sorted(syns_set, key=lambda s: (len(s), s.casefold())))

        domains = tuple(sorted({o.domain for o in obs_list if o.domain}))
        member_keys = tuple(sorted(cl["member_keys"]))

        spec = AttrSpec(
            key=final_key,
            section=section,
            kind=kind,
            unit=unit,
            synonyms=synonyms,
            tolerance=0.03 if kind == "number" else 0.0,
            weight=0.75 if is_univ else 0.6,
        )
        results.append(
            OpenAttrCluster(
                canonical_key=final_key,
                dimension=dim,
                kind=kind,
                unit=unit,
                spec=spec,
                observations=tuple(obs_list),
                member_keys=member_keys,
                domains=domains,
                is_universal=is_univ,
            )
        )

    results.sort(key=lambda c: (-len(c.domains), 0 if c.is_universal else 1, c.canonical_key))
    return results


__all__ = [
    "ALL_DIMENSIONS",
    "OpenAttrCluster",
    "OpenObservation",
    "POLAR_ANTONYM_GROUPS",
    "PhysicalDimension",
    "UNIT_DIMENSION",
    "UNIVERSAL_KEY_SYNONYMS",
    "canonicalize_open_key",
    "cluster_open_attributes",
    "extract_unit_from_key",
    "has_polar_conflict",
    "parse_open_value",
    "translate_key_tokens",
    "unit_dimension",
]
