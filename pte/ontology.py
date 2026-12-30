"""Compact attribute ontology: canonical keys, synonyms (multi-lingual), units, tolerances, ranges.

Real deployment loads this from versioned YAML; the prototype keeps it inline.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass(frozen=True)
class AttrSpec:
    key: str
    section: str                       # core | attributes
    kind: str                          # number | string | bool | list | enum
    unit: str | None = None
    synonyms: tuple[str, ...] = ()
    tolerance: float = 0.0             # relative, for numbers
    range: tuple[float, float] | None = None
    variant_specific: bool = False
    weight: float = 1.0                # importance for hole-driven priority
    expected_in: tuple[str, ...] = ("retail", "datasheet")
    human: dict[str, str] = field(default_factory=dict)  # query words per lang


CORE: list[AttrSpec] = [
    AttrSpec("weight_g", "core", "number", "g", ("weight", "вага", "вес", "gewicht", "masa", "waga", "net weight", "product weight"),
             tolerance=0.03, range=(1, 500_000), weight=1.0, human={"en": "weight", "uk": "вага", "de": "Gewicht"}),
    AttrSpec("length_mm", "core", "number", "mm", ("length", "довжина", "länge", "długość"), tolerance=0.03, range=(1, 20_000)),
    AttrSpec("width_mm", "core", "number", "mm", ("width", "ширина", "breite", "szerokość"), tolerance=0.03, range=(1, 20_000)),
    AttrSpec("height_mm", "core", "number", "mm", ("height", "висота", "höhe", "wysokość"), tolerance=0.03, range=(1, 20_000)),
    AttrSpec("color", "core", "string", None, ("color", "colour", "колір", "цвет", "farbe", "kolor"), variant_specific=True, weight=0.6),
    AttrSpec("warranty_months", "core", "number", "months", ("warranty", "гарантія", "гарантия", "garantie", "gwarancja"),
             tolerance=0.0, range=(0, 240), weight=0.7, expected_in=("retail",), human={"en": "warranty", "uk": "гарантія", "de": "Garantie"}),
    AttrSpec("country_of_origin", "core", "string", None, ("country of origin", "made in", "країна виробник", "страна производитель", "herstellungsland"), weight=0.4),
    AttrSpec("in_the_box", "core", "list", None, ("in the box", "package contents", "комплектація", "комплектация", "lieferumfang", "scope of delivery"), weight=0.5, variant_specific=True),
]

POWER_TOOLS: list[AttrSpec] = [
    AttrSpec("voltage_v", "attributes", "number", "V", ("voltage", "battery voltage", "напруга", "напряжение", "spannung", "akkuspannung", "napięcie"),
             tolerance=0.0, range=(1, 1000), weight=1.0),
    AttrSpec("max_torque_hard_nm", "attributes", "number", "Nm", ("max torque hard", "max. torque (hard)", "torque hard", "max torque", "maximum torque", "max. torque", "hard torque", "крутний момент жорсткий", "крутящий момент жесткий", "drehmoment hart", "max. drehmoment"),
             tolerance=0.0, range=(0.1, 5000), weight=1.0, human={"en": "torque", "uk": "крутний момент", "de": "Drehmoment"}),
    AttrSpec("max_torque_soft_nm", "attributes", "number", "Nm", ("max torque soft", "max. torque (soft)", "torque soft", "soft torque", "крутний момент м'який", "drehmoment weich"),
             tolerance=0.0, range=(0.1, 5000), weight=0.7),
    AttrSpec("no_load_speed_rpm", "attributes", "number", "rpm", ("no-load speed", "no load speed", "rated speed", "швидкість холостого ходу", "число оборотов", "leerlaufdrehzahl", "obroty"),
             tolerance=0.02, range=(1, 100_000), weight=0.8, human={"en": "no-load speed", "uk": "обороти", "de": "Leerlaufdrehzahl"}),
    AttrSpec("chuck_capacity_mm", "attributes", "string", None, ("chuck capacity", "chuck range", "діаметр патрона", "патрон", "bohrfutterspannbereich"), weight=0.6),
    AttrSpec("chuck_type", "attributes", "string", None, ("chuck type", "chuck", "тип патрона", "bohrfutter"), weight=0.5),
    AttrSpec("battery_capacity_ah", "attributes", "number", "Ah", ("battery capacity", "ємність акумулятора", "емкость аккумулятора", "akkukapazität"),
             tolerance=0.0, range=(0.1, 100), weight=0.8, variant_specific=True),
    AttrSpec("motor_type", "attributes", "enum", None, ("motor type", "motor", "тип двигуна", "тип двигателя", "motortyp"), weight=0.6),
    AttrSpec("battery_included", "attributes", "bool", None, ("battery included", "batteries included", "акумулятор в комплекті", "akku im lieferumfang"), variant_specific=True, weight=0.5),
]

SMARTPHONES: list[AttrSpec] = [
    AttrSpec("display_in", "attributes", "number", "in", ("display size", "screen size", "діагональ", "диагональ", "displaygröße"), tolerance=0.02, range=(2, 15), weight=1.0),
    AttrSpec("storage_gb", "attributes", "number", "GB", ("storage", "internal storage", "вбудована пам'ять", "встроенная память", "speicher"), tolerance=0.0, range=(1, 4096), variant_specific=True, weight=1.0),
    AttrSpec("ram_gb", "attributes", "number", "GB", ("ram", "memory", "оперативна пам'ять", "оперативная память", "arbeitsspeicher"), tolerance=0.0, range=(0.5, 64), weight=0.9),
    AttrSpec("battery_mah", "attributes", "number", "mAh", ("battery", "battery capacity", "акумулятор", "аккумулятор", "akku"), tolerance=0.02, range=(500, 30000), weight=0.9),
    AttrSpec("chipset", "attributes", "string", None, ("chipset", "processor", "soc", "процесор", "процессор", "prozessor"), weight=0.9),
]

CATEGORIES: dict[str, dict] = {
    "generic": {"path": ["generic"], "attrs": [], "keywords": []},
    "tools/power_tools": {"path": ["tools", "power_tools"], "attrs": POWER_TOOLS,
                          "keywords": ["drill", "driver", "screwdriver", "шуруповерт", "шуруповёрт", "дриль", "дрель", "akkuschrauber", "bohrschrauber", "grinder", "болгарка", "gsr", "gsb", "gdr", "dhp", "dga", "dtd", "impact"]},
    "electronics/smartphones": {"path": ["electronics", "smartphones"], "attrs": SMARTPHONES,
                                "keywords": ["iphone", "galaxy", "smartphone", "смартфон", "pixel", "xiaomi", "redmi", "телефон"]},
}

VARIANT_AXES: dict[str, list[str]] = {
    "tools/power_tools": ["kit", "battery_capacity_ah", "color"],
    "electronics/smartphones": ["color", "storage_gb", "region"],
    "generic": ["color"],
}

BRAND_LEXICON = {
    "bosch": {
        "aliases": ["bosch", "bosch professional"],
        "langs": ["en", "de", "uk"],
        "domains": ["bosch-professional.com", "bosch-diy.com", "bosch-home.com"],
    },
    "makita": {
        "aliases": ["makita"],
        "langs": ["en", "ja", "uk"],
        "domains": ["makitatools.com", "makita.biz", "makita.de", "makita.ua"],
    },
    "dewalt": {
        "aliases": ["dewalt", "de walt"],
        "langs": ["en", "uk"],
        "domains": ["dewalt.com", "dewalt.co.uk", "dewalt.eu"],
    },
    "milwaukee": {
        "aliases": ["milwaukee"],
        "langs": ["en", "de"],
        "domains": ["milwaukeetool.com", "milwaukeetool.eu"],
    },
    "apple": {
        "aliases": ["apple", "iphone"],
        "langs": ["en"],
        "domains": ["apple.com", "support.apple.com"],
    },
    "samsung": {
        "aliases": ["samsung", "galaxy"],
        "langs": ["en", "ko"],
        "domains": ["samsung.com"],
    },
    "xiaomi": {
        "aliases": ["xiaomi", "redmi", "poco"],
        "langs": ["en", "zh"],
        "domains": ["mi.com"],
    },
    "fluke": {
        "aliases": ["fluke"],
        "langs": ["en"],
        "domains": ["fluke.com"],
    },
    "siemens": {
        "aliases": ["siemens"],
        "langs": ["en", "de"],
        "domains": ["siemens.com", "mall.industry.siemens.com"],
    },
    "skf": {
        "aliases": ["skf"],
        "langs": ["en", "de"],
        "domains": ["skf.com"],
    },
    "lenovo": {
        "aliases": ["lenovo", "thinkpad"],
        "langs": ["en"],
        "domains": ["psref.lenovo.com", "lenovo.com"],
    },
    "creality": {
        "aliases": ["creality", "ender"],
        "langs": ["en", "zh"],
        "domains": ["creality.com"],
    },
    "bambu": {
        "aliases": ["bambu lab", "bambulab", "bambu"],
        "langs": ["en", "zh"],
        "domains": ["bambulab.com"],
    },
}


def brand_domains(brand: str | None) -> list[str]:
    if not brand:
        return []
    key = brand.strip().lower()
    if key in BRAND_LEXICON:
        return list(BRAND_LEXICON[key].get("domains", []))
    for info in BRAND_LEXICON.values():
        if key in [a.lower() for a in info.get("aliases", [])]:
            return list(info.get("domains", []))
    return []


def specs_for(category: str) -> list[AttrSpec]:
    return CORE + CATEGORIES.get(category, CATEGORIES["generic"])["attrs"]


def spec_index(category: str) -> dict[str, AttrSpec]:
    return {s.key: s for s in specs_for(category)}


def synonym_index(category: str) -> list[tuple[str, AttrSpec]]:
    """Longest-synonym-first list for greedy key matching."""
    pairs = [(syn.lower(), s) for s in specs_for(category) for syn in (s.key.replace("_", " "),) + s.synonyms]
    return sorted(pairs, key=lambda p: -len(p[0]))


def category_path(category: str) -> list[str]:
    return CATEGORIES.get(category, CATEGORIES["generic"])["path"]


def _key_norm(k: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", k.lower())).strip()


def map_key(key: str, syn: list[tuple[str, AttrSpec]]) -> AttrSpec | None:
    k = _key_norm(key)
    for s, spec in syn:
        s = _key_norm(s)
        if k == s or k.startswith(s + " ") or k.endswith(" " + s) or (len(s) > 5 and s in k):
            return spec
    return None
