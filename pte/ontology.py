"""Attribute ontology loader, inheritance registry, Schema-on-Demand, and Auto-Growth helpers.

Loads versioned YAML files from ``ontologies/`` (or ``$PTE_ONTOLOGY_DIR``). Falls back to an inline
registry only when the directory is missing or PyYAML is not installed. Invalid YAML or broken
``extends`` graphs raise :class:`OntologyValidationError`.
"""
from __future__ import annotations

import json
import os
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import yaml  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover - fallback when PyYAML is absent
    yaml = None  # type: ignore[assignment]


DEFAULT_ONTOLOGY_DIR = Path(__file__).resolve().parent.parent / "ontologies"
VALID_KINDS = frozenset({"number", "string", "bool", "list", "enum"})
VALID_SECTIONS = frozenset({"core", "attributes"})

IDENTITY_STOP_KEYS: frozenset[str] = frozenset({
    "brand", "manufacturer", "model", "product_name", "productname", "mpn",
    "part_number", "order_number", "article_number", "sku", "ean", "upc",
    "gtin", "gtin8", "gtin12", "gtin13", "gtin14", "asin", "title", "name",
    "description",
})

UI_AND_BOILERPLATE_STOP_KEYS: frozenset[str] = frozenset({
    "also_see", "see_also", "related", "reply", "posted_by", "author",
    "comment", "review", "rating", "price", "availability", "shipping",
    "delivery", "seller", "category", "share", "note", "warning", "source",
    "url", "date", "page", "buy", "cart",
})

_PLACEHOLDER_VALUES: frozenset[str] = frozenset({
    "", "-", "--", "—", "–", "n/a", "na", "none", "null", "nil", "unknown",
    "tbd", "tba", "?", "...", "невідомо", "немає", "нет", "не указано",
})

_UNIT_IN_PARENS_RE = re.compile(r"\s*[\(\[]\s*[^\)\]]{1,24}\s*[\)\]]\s*$")
_URL_RE = re.compile(r"(?:https?://|www\.)", re.IGNORECASE)
_HAS_LETTER_RE = re.compile(r"[a-zA-Zа-яА-ЯёЁіІїЇєЄ]")
_NON_ALNUM_RE = re.compile(r"[^\w]+", re.UNICODE)


class OntologyValidationError(ValueError):
    """Raised when ontology YAML files are malformed or have invalid inheritance."""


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


AttributeDef = AttrSpec


@dataclass(frozen=True)
class CategoryDef:
    id: str
    path: list[str]
    extends: str | None = None
    attrs: list[AttrSpec] = field(default_factory=list)          # resolved (inherited + own)
    own_attrs: list[AttrSpec] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)
    variant_axes: list[str] = field(default_factory=list)
    discriminative_fields: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class OntologySuggestion:
    key: str
    category: str | None
    seen_count: int
    domain_count: int
    inferred_kind: str
    inferred_unit: str | None
    sample_values: list[str] = field(default_factory=list)
    suggested_spec: dict[str, Any] = field(default_factory=dict)


def _attr_from_dict(raw: Mapping[str, Any], default_section: str = "attributes") -> AttrSpec:
    if not isinstance(raw, Mapping):
        raise OntologyValidationError(f"Attribute definition must be a mapping, got {type(raw).__name__}")
    key = raw.get("key")
    if not isinstance(key, str) or not key.strip():
        raise OntologyValidationError(f"Attribute missing valid 'key': {raw!r}")
    key = key.strip()
    section = str(raw.get("section") or default_section).strip()
    if section not in VALID_SECTIONS:
        raise OntologyValidationError(f"Attribute '{key}' has invalid section '{section}'")
    kind = str(raw.get("kind") or "string").strip()
    if kind not in VALID_KINDS:
        raise OntologyValidationError(f"Attribute '{key}' has invalid kind '{kind}'")
    unit_raw = raw.get("unit")
    unit = str(unit_raw).strip() if unit_raw not in (None, "") else None
    synonyms_raw = raw.get("synonyms") or ()
    if not isinstance(synonyms_raw, (list, tuple)):
        raise OntologyValidationError(f"Attribute '{key}' synonyms must be a list")
    synonyms = tuple(str(s).strip() for s in synonyms_raw if str(s).strip())
    tol = float(raw.get("tolerance", 0.0) or 0.0)
    rng_raw = raw.get("range")
    rng: tuple[float, float] | None = None
    if rng_raw is not None:
        if not isinstance(rng_raw, (list, tuple)) or len(rng_raw) != 2:
            raise OntologyValidationError(f"Attribute '{key}' range must be a 2-element list")
        lo, hi = float(rng_raw[0]), float(rng_raw[1])
        if lo > hi:
            raise OntologyValidationError(f"Attribute '{key}' range min > max: {lo} > {hi}")
        rng = (lo, hi)
    expected_raw = raw.get("expected_in") or ("retail", "datasheet")
    expected_in = tuple(str(x).strip() for x in expected_raw if str(x).strip())
    human_raw = raw.get("human") or {}
    human = {str(k): str(v) for k, v in human_raw.items()} if isinstance(human_raw, Mapping) else {}
    return AttrSpec(
        key=key,
        section=section,
        kind=kind,
        unit=unit,
        synonyms=synonyms,
        tolerance=tol,
        range=rng,
        variant_specific=bool(raw.get("variant_specific", False)),
        weight=float(raw.get("weight", 1.0) if raw.get("weight") is not None else 1.0),
        expected_in=expected_in,
        human=human,
    )


def _merge_attrs(parent_attrs: Sequence[AttrSpec], child_attrs: Sequence[AttrSpec]) -> list[AttrSpec]:
    """Merge attribute lists preserving parent order; child overrides parent by key."""
    merged: dict[str, AttrSpec] = {}
    for spec in parent_attrs:
        merged[spec.key] = spec
    for spec in child_attrs:
        merged[spec.key] = spec
    return list(merged.values())


def _ordered_category_dict(categories: Mapping[str, CategoryDef]) -> dict[str, dict[str, Any]]:
    """Build legacy CATEGORIES dict with required priority order."""
    priority = ["generic", "tools/power_tools", "electronics/smartphones"]
    ordered_keys = [k for k in priority if k in categories]
    ordered_keys.extend(sorted(k for k in categories if k not in priority))
    out: dict[str, dict[str, Any]] = {}
    for key in ordered_keys:
        c = categories[key]
        out[key] = {
            "path": list(c.path),
            "attrs": list(c.attrs),
            "keywords": list(c.keywords),
            "discriminative_fields": list(c.discriminative_fields),
            "variant_axes": list(c.variant_axes),
            "parent": c.extends,
        }
    return out


class OntologyRegistry:
    """Resolved ontology loaded from YAML or inline fallback."""

    def __init__(
        self,
        *,
        version: str,
        core_attrs: list[AttrSpec],
        categories: dict[str, CategoryDef],
        enums: dict[str, dict[str, list[str]]],
        brands: dict[str, dict[str, Any]],
        source: str = "yaml",
    ) -> None:
        self.version = version
        self.core_attrs = list(core_attrs)
        self.categories = dict(categories)
        self.enums = {k: {vk: list(vs) for vk, vs in v.items()} for k, v in enums.items()}
        self.brands = {k: dict(v) for k, v in brands.items()}
        self.source = source
        self.categories_legacy = _ordered_category_dict(self.categories)
        self.variant_axes = {k: list(v["variant_axes"]) for k, v in self.categories_legacy.items()}
        all_attrs: dict[str, AttrSpec] = {s.key: s for s in self.core_attrs}
        for c in self.categories.values():
            for s in c.attrs:
                all_attrs.setdefault(s.key, s)
        self.attrs = all_attrs

    def get_category(self, category: str) -> CategoryDef | None:
        if category in self.categories:
            return self.categories[category]
        if category == "core" and "generic" in self.categories:
            return self.categories["generic"]
        return None

    def list_categories(self) -> list[str]:
        return list(self.categories_legacy.keys())

    def specs_for(self, category: str, extra_specs: Sequence[AttrSpec] | None = None) -> list[AttrSpec]:
        cat = self.get_category(category) or self.categories.get("generic")
        base = _merge_attrs(self.core_attrs, cat.attrs if cat else [])
        if extra_specs:
            base = _merge_attrs(base, extra_specs)
        return base


def _resolve_raw_nodes(raw_nodes: dict[str, dict[str, Any]]) -> dict[str, CategoryDef]:
    """Validate ``extends`` links via DFS (cycle & unknown parent checks) and resolve inheritance."""
    if "core" not in raw_nodes:
        raise OntologyValidationError("Ontology is missing required root node 'core'")

    state: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done
    resolved_attrs: dict[str, list[AttrSpec]] = {}
    resolved_axes: dict[str, list[str]] = {}
    resolved_disc: dict[str, list[str]] = {}
    resolved_defs: dict[str, CategoryDef] = {}

    def dfs(node_id: str, stack: list[str]) -> None:
        st = state.get(node_id, 0)
        if st == 2:
            return
        if st == 1:
            cycle = " -> ".join(stack + [node_id])
            raise OntologyValidationError(f"Cycle detected in ontology extends graph: {cycle}")
        state[node_id] = 1
        data = raw_nodes[node_id]
        parent_id = data.get("extends")
        if parent_id is not None:
            if not isinstance(parent_id, str) or parent_id not in raw_nodes:
                raise OntologyValidationError(f"Ontology node '{node_id}' extends unknown parent '{parent_id}'")
            dfs(parent_id, stack + [node_id])
            parent_attrs = resolved_attrs[parent_id]
            parent_axes = resolved_axes[parent_id]
            parent_disc = resolved_disc[parent_id]
        else:
            parent_attrs = []
            parent_axes = []
            parent_disc = []

        own_raw = data.get("attributes") or []
        if not isinstance(own_raw, list):
            raise OntologyValidationError(f"Ontology node '{node_id}' 'attributes' must be a list")
        own_attrs = [_attr_from_dict(a, default_section="attributes") for a in own_raw]
        merged_attrs = _merge_attrs(parent_attrs, own_attrs)

        axes_raw = data.get("variant_axes")
        axes = [str(x) for x in axes_raw] if axes_raw is not None else list(parent_axes)

        disc_raw = data.get("discriminative_fields")
        disc = [str(x) for x in disc_raw] if disc_raw is not None else list(parent_disc)

        path_raw = data.get("path")
        if path_raw and isinstance(path_raw, list):
            path = [str(p) for p in path_raw]
        elif node_id == "core":
            path = ["generic"]
        else:
            path = node_id.split("/")

        kw_raw = data.get("keywords") or []
        keywords = [str(k).strip() for k in kw_raw if str(k).strip()]

        resolved_attrs[node_id] = merged_attrs
        resolved_axes[node_id] = axes
        resolved_disc[node_id] = disc
        out_id = "generic" if node_id == "core" else node_id
        resolved_defs[out_id] = CategoryDef(
            id=out_id,
            path=path,
            extends=parent_id,
            attrs=merged_attrs,
            own_attrs=own_attrs,
            keywords=keywords,
            variant_axes=axes,
            discriminative_fields=disc,
        )
        state[node_id] = 2

    for nid in raw_nodes:
        dfs(nid, [])

    return resolved_defs


def _build_builtin_registry() -> OntologyRegistry:
    """Minimal inline fallback used only when ontologies/ is absent or PyYAML is missing."""
    core_attrs: list[AttrSpec] = [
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
    power_tools: list[AttrSpec] = [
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
    smartphones: list[AttrSpec] = [
        AttrSpec("display_in", "attributes", "number", "in", ("display size", "screen size", "діагональ", "диагональ", "displaygröße"), tolerance=0.02, range=(2, 15), weight=1.0),
        AttrSpec("storage_gb", "attributes", "number", "GB", ("storage", "internal storage", "вбудована пам'ять", "встроенная память", "speicher"), tolerance=0.0, range=(1, 4096), variant_specific=True, weight=1.0),
        AttrSpec("ram_gb", "attributes", "number", "GB", ("ram", "memory", "оперативна пам'ять", "оперативная память", "arbeitsspeicher"), tolerance=0.0, range=(0.5, 64), weight=0.9),
        AttrSpec("battery_mah", "attributes", "number", "mAh", ("battery", "battery capacity", "акумулятор", "аккумулятор", "akku"), tolerance=0.02, range=(500, 30000), weight=0.9),
        AttrSpec("chipset", "attributes", "string", None, ("chipset", "processor", "soc", "процесор", "процессор", "prozessor"), weight=0.9),
    ]
    categories = {
        "generic": CategoryDef(
            id="generic", path=["generic"], extends=None, attrs=[], own_attrs=[], keywords=[],
            variant_axes=["color"], discriminative_fields=["weight_g", "length_mm", "width_mm", "height_mm"],
        ),
        "tools/power_tools": CategoryDef(
            id="tools/power_tools", path=["tools", "power_tools"], extends="core", attrs=power_tools, own_attrs=power_tools,
            keywords=["drill", "driver", "screwdriver", "шуруповерт", "шуруповёрт", "дриль", "дрель", "akkuschrauber", "bohrschrauber", "grinder", "болгарка", "gsr", "gsb", "gdr", "dhp", "dga", "dtd", "impact"],
            variant_axes=["kit", "battery_capacity_ah", "color"],
            discriminative_fields=["voltage_v", "max_torque_hard_nm", "max_torque_soft_nm", "no_load_speed_rpm", "chuck_type", "weight_g"],
        ),
        "electronics/smartphones": CategoryDef(
            id="electronics/smartphones", path=["electronics", "smartphones"], extends="core", attrs=smartphones, own_attrs=smartphones,
            keywords=["iphone", "galaxy", "smartphone", "смартфон", "pixel", "xiaomi", "redmi", "телефон"],
            variant_axes=["color", "storage_gb", "region"],
            discriminative_fields=["display_in", "battery_mah", "chipset", "ram_gb"],
        ),
    }
    enums = {
        "motor_type": {
            "brushless": ["brushless", "безщітковий", "бесщеточный", "bürstenlos", "bl"],
            "brushed": ["brushed", "щітковий", "щеточный", "bürsten"],
        }
    }
    brands = {
        "bosch": {"aliases": ["bosch", "bosch professional"], "langs": ["en", "de", "uk"], "domains": ["bosch-professional.com", "bosch-diy.com", "bosch-home.com"]},
        "makita": {"aliases": ["makita"], "langs": ["en", "ja", "uk"], "domains": ["makitatools.com", "makita.biz", "makita.de", "makita.ua"]},
        "dewalt": {"aliases": ["dewalt", "de walt"], "langs": ["en", "uk"], "domains": ["dewalt.com", "dewalt.co.uk", "dewalt.eu"]},
        "milwaukee": {"aliases": ["milwaukee"], "langs": ["en", "de"], "domains": ["milwaukeetool.com", "milwaukeetool.eu"]},
        "apple": {"aliases": ["apple", "iphone"], "langs": ["en"], "domains": ["apple.com", "support.apple.com"]},
        "samsung": {"aliases": ["samsung", "galaxy"], "langs": ["en", "ko"], "domains": ["samsung.com"]},
        "xiaomi": {"aliases": ["xiaomi", "redmi", "poco"], "langs": ["en", "zh"], "domains": ["mi.com"]},
        "fluke": {"aliases": ["fluke"], "langs": ["en"], "domains": ["fluke.com"]},
        "siemens": {"aliases": ["siemens"], "langs": ["en", "de"], "domains": ["siemens.com", "mall.industry.siemens.com"]},
        "skf": {"aliases": ["skf"], "langs": ["en", "de"], "domains": ["skf.com"]},
        "lenovo": {"aliases": ["lenovo", "thinkpad"], "langs": ["en"], "domains": ["psref.lenovo.com", "lenovo.com"]},
        "creality": {"aliases": ["creality", "ender"], "langs": ["en", "zh"], "domains": ["creality.com"]},
        "bambu": {"aliases": ["bambu lab", "bambulab", "bambu"], "langs": ["en", "zh"], "domains": ["bambulab.com"]},
    }
    return OntologyRegistry(version="2026.09", core_attrs=core_attrs, categories=categories, enums=enums, brands=brands, source="builtin")


_BUILTIN_REGISTRY = _build_builtin_registry()
_ACTIVE_REGISTRY: OntologyRegistry | None = None


def load_ontology(directory: str | Path | None = None) -> OntologyRegistry:
    """Load ontology YAML files from *directory* (default: ``$PTE_ONTOLOGY_DIR`` or ``./ontologies``)."""
    explicit = directory is not None
    if directory is None:
        env_dir = os.getenv("PTE_ONTOLOGY_DIR")
        target = Path(env_dir) if env_dir else DEFAULT_ONTOLOGY_DIR
    else:
        target = Path(directory)

    if not target.exists() or not target.is_dir():
        if explicit:
            raise OntologyValidationError(f"Ontology directory not found: {target}")
        return _BUILTIN_REGISTRY

    if yaml is None:
        if explicit:
            raise OntologyValidationError("PyYAML is required to load ontology YAML files")
        return _BUILTIN_REGISTRY

    yaml_files = sorted(list(target.glob("*.yaml")) + list(target.glob("*.yml")))
    if not yaml_files:
        if explicit:
            raise OntologyValidationError(f"No YAML files found in ontology directory: {target}")
        return _BUILTIN_REGISTRY

    raw_nodes: dict[str, dict[str, Any]] = {}
    for fp in yaml_files:
        try:
            doc = yaml.safe_load(fp.read_text(encoding="utf-8"))
        except Exception as exc:
            raise OntologyValidationError(f"Failed to parse ontology YAML '{fp.name}': {exc}") from exc
        if not isinstance(doc, Mapping):
            raise OntologyValidationError(f"Ontology file '{fp.name}' must contain a YAML mapping")
        node_id = doc.get("id")
        if not isinstance(node_id, str) or not node_id.strip():
            raise OntologyValidationError(f"Ontology file '{fp.name}' is missing required 'id'")
        node_id = node_id.strip()
        if node_id in raw_nodes:
            raise OntologyValidationError(f"Duplicate ontology node id '{node_id}' in '{fp.name}'")
        raw_nodes[node_id] = dict(doc)

    categories = _resolve_raw_nodes(raw_nodes)
    core_node = raw_nodes["core"]
    version = str(core_node.get("ontology_version") or "2026.12")
    core_raw = core_node.get("core_attributes") or []
    if not isinstance(core_raw, list):
        raise OntologyValidationError("core.yaml 'core_attributes' must be a list")
    core_attrs = [_attr_from_dict(a, default_section="core") for a in core_raw]

    enums: dict[str, dict[str, list[str]]] = {}
    raw_enums = core_node.get("enums") or {}
    if isinstance(raw_enums, Mapping):
        for ek, ev in raw_enums.items():
            if isinstance(ev, Mapping):
                enums[str(ek)] = {str(vk): [str(s) for s in (vs or [])] for vk, vs in ev.items()}

    brands: dict[str, dict[str, Any]] = {}
    raw_brands = core_node.get("brands") or {}
    if isinstance(raw_brands, Mapping):
        for bk, bv in raw_brands.items():
            if isinstance(bv, Mapping):
                brands[str(bk).lower()] = {
                    "aliases": [str(a) for a in bv.get("aliases", [])],
                    "langs": [str(l) for l in bv.get("langs", ["en"])],
                    "domains": [str(d) for d in bv.get("domains", [])],
                }

    return OntologyRegistry(
        version=version,
        core_attrs=core_attrs,
        categories=categories,
        enums=enums,
        brands=brands,
        source=str(target),
    )


def get_ontology() -> OntologyRegistry:
    global _ACTIVE_REGISTRY
    if _ACTIVE_REGISTRY is None:
        _ACTIVE_REGISTRY = load_ontology()
    return _ACTIVE_REGISTRY


def get_ontology_version() -> str:
    return get_ontology().version


# Module-level backwards-compatible exports populated from active registry
_INIT = get_ontology()
ONTOLOGY_VERSION: str = _INIT.version
CORE: list[AttrSpec] = list(_INIT.core_attrs)
POWER_TOOLS: list[AttrSpec] = list(_INIT.categories.get("tools/power_tools", CategoryDef("tools/power_tools", ["tools", "power_tools"])).attrs)
SMARTPHONES: list[AttrSpec] = list(_INIT.categories.get("electronics/smartphones", CategoryDef("electronics/smartphones", ["electronics", "smartphones"])).attrs)
CATEGORIES: dict[str, dict[str, Any]] = _INIT.categories_legacy
ATTRS: dict[str, AttrSpec] = _INIT.attrs
VARIANT_AXES: dict[str, list[str]] = _INIT.variant_axes
BRAND_LEXICON: dict[str, dict[str, Any]] = _INIT.brands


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


def list_categories() -> list[str]:
    return get_ontology().list_categories()


def get_category(category: str) -> CategoryDef | None:
    return get_ontology().get_category(category)


def specs_for(category: str, extra_specs: Sequence[AttrSpec] | None = None) -> list[AttrSpec]:
    base = _merge_attrs(CORE, CATEGORIES.get(category, CATEGORIES["generic"])["attrs"])
    if extra_specs:
        base = _merge_attrs(base, extra_specs)
    return base


def spec_index(category: str, extra_specs: Sequence[AttrSpec] | None = None) -> dict[str, AttrSpec]:
    return {s.key: s for s in specs_for(category, extra_specs=extra_specs)}


def synonym_index(category: str, extra_specs: Sequence[AttrSpec] | None = None) -> list[tuple[str, AttrSpec]]:
    """Longest-synonym-first list for greedy key matching."""
    pairs = [
        (syn.lower(), s)
        for s in specs_for(category, extra_specs=extra_specs)
        for syn in (s.key.replace("_", " "),) + s.synonyms
    ]
    return sorted(pairs, key=lambda p: -len(p[0]))


def category_path(category: str) -> list[str]:
    return list(CATEGORIES.get(category, CATEGORIES["generic"])["path"])


def _key_norm(k: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", k.lower())).strip()


def map_key(key: str, syn: list[tuple[str, AttrSpec]]) -> AttrSpec | None:
    k = _key_norm(key)
    for s, spec in syn:
        s = _key_norm(s)
        if k == s or k.startswith(s + " ") or k.endswith(" " + s) or (len(s) > 5 and s in k):
            return spec
    return None


def attribute_by_alias(alias: str, category: str = "generic") -> AttrSpec | None:
    return map_key(alias, synonym_index(category))


def schema_for_category(category: str) -> dict[str, Any]:
    """Return a JSON-serializable schema description for *category*."""
    specs = specs_for(category)
    props: dict[str, Any] = {}
    for s in specs:
        entry: dict[str, Any] = {
            "section": s.section,
            "kind": s.kind,
            "weight": s.weight,
            "variant_specific": s.variant_specific,
        }
        if s.unit is not None:
            entry["unit"] = s.unit
        if s.range is not None:
            entry["range"] = list(s.range)
        if s.synonyms:
            entry["synonyms"] = list(s.synonyms)
        props[s.key] = entry
    return {
        "category": category,
        "path": category_path(category),
        "ontology_version": get_ontology_version(),
        "variant_axes": list(VARIANT_AXES.get(category, VARIANT_AXES.get("generic", ["color"]))),
        "properties": props,
    }


def detect_category(text: str, brand: str | None = None) -> tuple[str, float]:
    """Detect the best matching category id from free text."""
    low = (text or "").lower()
    if brand:
        low = f"{brand.lower()} {low}"
    best_cat = "generic"
    best_score = 0.0
    for cat_id, info in CATEGORIES.items():
        if cat_id == "generic":
            continue
        keywords = info.get("keywords") or []
        if not keywords:
            continue
        hits = 0
        for kw in keywords:
            kw_l = kw.lower()
            if " " in kw_l or "-" in kw_l:
                if kw_l in low:
                    hits += 2
            elif any(ch.isdigit() for ch in kw_l) and any(ch.isalpha() for ch in kw_l):
                if re.search(rf"(?<![\w]){re.escape(kw_l)}", low):
                    hits += 1
            elif re.search(rf"(?<![\w]){re.escape(kw_l)}(?![\w])", low):
                hits += 1
        if hits > 0:
            score = min(0.95, 0.55 + 0.15 * hits)
            if score > best_score:
                best_score = score
                best_cat = cat_id
    if best_cat == "generic":
        return ("generic", 0.35)
    return (best_cat, round(best_score, 2))


# ---------------------------------------------------------------------------
# Schema-on-Demand
# ---------------------------------------------------------------------------

def _parse_dsl_item(item: str) -> AttrSpec:
    parts = [p.strip() for p in item.split(":")]
    raw_key = parts[0]
    key = normalize_extra_key(raw_key) or re.sub(r"[^\w]+", "_", raw_key.lower()).strip("_")
    if not key:
        raise OntologyValidationError(f"Invalid custom schema attribute: {item!r}")
    kind = parts[1].lower() if len(parts) >= 2 and parts[1] else "string"
    if kind in ("float", "int", "num"):
        kind = "number"
    elif kind in ("boolean", "flag"):
        kind = "bool"
    elif kind in ("str", "text"):
        kind = "string"
    elif kind in ("array", "items"):
        kind = "list"
    if kind not in VALID_KINDS:
        raise OntologyValidationError(f"Unknown kind '{kind}' in custom schema item {item!r}")
    unit = parts[2] if len(parts) >= 3 and parts[2] else None
    return AttrSpec(key=key, section="attributes", kind=kind, unit=unit, synonyms=(raw_key.strip(), key.replace("_", " ")), weight=0.9)


def _from_json_schema(obj: Mapping[str, Any]) -> list[AttrSpec]:
    props = obj.get("properties")
    if not isinstance(props, Mapping):
        raise OntologyValidationError("JSON Schema must contain a 'properties' mapping")
    specs: list[AttrSpec] = []
    for k, v in props.items():
        if not isinstance(v, Mapping):
            continue
        t = str(v.get("type") or "string").lower()
        if t in ("number", "integer"):
            kind = "number"
        elif t == "boolean":
            kind = "bool"
        elif t == "array":
            kind = "list"
        elif "enum" in v:
            kind = "enum"
        else:
            kind = "string"
        unit = v.get("unit") or v.get("x-unit")
        syns_raw = v.get("synonyms") or v.get("x-synonyms") or ()
        syns = tuple(str(s) for s in syns_raw) if isinstance(syns_raw, (list, tuple)) else ()
        if not syns and v.get("title"):
            syns = (str(v["title"]),)
        rng = None
        if "minimum" in v and "maximum" in v:
            rng = (float(v["minimum"]), float(v["maximum"]))
        specs.append(AttrSpec(
            key=str(k).strip(),
            section="attributes",
            kind=kind,
            unit=str(unit) if unit else None,
            synonyms=syns,
            range=rng,
            weight=float(v.get("weight", 0.9)),
        ))
    return specs


def parse_custom_schema(schema_input: str | Path | Sequence[Any] | Mapping[str, Any] | None) -> list[AttrSpec]:
    """Parse ad-hoc custom attribute definitions WITHOUT mutating global ontology dicts.

    Supports:
    - CLI DSL string: ``"ip_rating,noise_level_db:number:dB,reversible:bool"``
    - Path to ``.json`` or ``.yaml``/``.yml`` file
    - JSON Schema mapping: ``{"type": "object", "properties": {...}}``
    - Sequence of ``str``, ``dict``, or ``AttrSpec``
    """
    if schema_input is None:
        return []
    if isinstance(schema_input, Path):
        return parse_custom_schema(str(schema_input))
    if isinstance(schema_input, Mapping):
        if "properties" in schema_input:
            return _from_json_schema(schema_input)
        if "attributes" in schema_input and isinstance(schema_input["attributes"], list):
            return parse_custom_schema(schema_input["attributes"])
        return [_attr_from_dict(schema_input)]
    if isinstance(schema_input, str):
        text = schema_input.strip()
        if not text:
            return []
        p = Path(text)
        if p.suffix.lower() in (".json", ".yaml", ".yml") and p.exists():
            raw_text = p.read_text(encoding="utf-8")
            if p.suffix.lower() == ".json":
                return parse_custom_schema(json.loads(raw_text))
            if yaml is None:
                raise OntologyValidationError("PyYAML is required to read YAML custom schema files")
            return parse_custom_schema(yaml.safe_load(raw_text))
        if text.startswith("{") or text.startswith("["):
            return parse_custom_schema(json.loads(text))
        return [_parse_dsl_item(tok) for tok in text.split(",") if tok.strip()]
    if isinstance(schema_input, Iterable):
        out: list[AttrSpec] = []
        for item in schema_input:
            if isinstance(item, AttrSpec):
                out.append(item)
            elif isinstance(item, Mapping):
                out.append(_attr_from_dict(item))
            elif isinstance(item, str) and item.strip():
                out.append(_parse_dsl_item(item))
            else:
                raise OntologyValidationError(f"Unsupported custom schema entry: {item!r}")
        return out
    raise OntologyValidationError(f"Unsupported custom schema type: {type(schema_input).__name__}")


# ---------------------------------------------------------------------------
# Extra collection & Auto-Growth
# ---------------------------------------------------------------------------

def normalize_extra_key(raw_key: str) -> str | None:
    """Normalize an unmapped attribute key to snake_case, or return None if noisy/invalid."""
    if not raw_key or not isinstance(raw_key, str):
        return None
    s = unicodedata.normalize("NFKC", raw_key).strip()
    if not s or "?" in s or _URL_RE.search(s):
        return None
    # Strip trailing parenthetical/bracketed units e.g. "Noise level (dB)" -> "Noise level"
    s = _UNIT_IN_PARENS_RE.sub("", s).strip()
    if not s:
        return None
    words = [w for w in re.split(r"[\s\-_/]+", s) if w]
    if len(words) > 6:
        return None
    snake = _NON_ALNUM_RE.sub("_", s.casefold()).strip("_")
    snake = re.sub(r"_+", "_", snake)
    if len(snake) < 3 or len(snake) > 48:
        return None
    if snake[0].isdigit():
        return None
    if not _HAS_LETTER_RE.search(snake):
        return None
    return snake


def is_valid_extra_candidate(
    raw_key: str,
    raw_val: str,
    span: str,
    *,
    extractor: str,
    page_kind: str,
    tier: str,
) -> bool:
    """Gate noisy keys/values before recording them into ``extra``."""
    norm = normalize_extra_key(raw_key)
    if norm is None:
        return False
    if norm in IDENTITY_STOP_KEYS or norm in UI_AND_BOILERPLATE_STOP_KEYS:
        return False
    if not isinstance(raw_val, str):
        return False
    val = raw_val.strip()
    if not val or len(val) > 160:
        return False
    if val.casefold() in _PLACEHOLDER_VALUES:
        return False
    if _URL_RE.search(val):
        return False
    if extractor == "kv" and (page_kind not in ("product", "document") or tier not in ("A", "B", "C")):
        return False
    return True


def infer_extra_spec(norm_key: str, raw_values: Sequence[str]) -> AttrSpec:
    """Infer an :class:`AttrSpec` (number with unit / bool / string) from observed raw values."""
    from .normalize import BOOL_FALSE, BOOL_TRUE, NUM_RE, UNIT_TABLE, canonical_string, nfkc, parse_number

    cleaned = [str(v).strip() for v in raw_values if str(v).strip()]
    if not cleaned:
        return AttrSpec(key=norm_key, section="attributes", kind="string", weight=0.5)

    # Check bool
    bool_hits = 0
    for v in cleaned:
        c = canonical_string(v)
        if c in BOOL_TRUE or c in BOOL_FALSE:
            bool_hits += 1
    if bool_hits / len(cleaned) >= 0.8:
        return AttrSpec(key=norm_key, section="attributes", kind="bool", weight=0.5)

    # Check number (with optional canonical unit)
    num_hits = 0
    units: Counter[str] = Counter()
    for v in cleaned:
        txt = nfkc(v).lower()
        m = NUM_RE.match(txt.strip())
        if not m:
            continue
        if parse_number(m.group(1)) is None:
            continue
        # Only count as pure number if match covers almost the whole string
        if m.end() < len(txt.strip()) * 0.85:
            continue
        num_hits += 1
        u = m.group(2).strip().rstrip(".")
        if u in UNIT_TABLE:
            units[UNIT_TABLE[u][0]] += 1
    if num_hits / len(cleaned) >= 0.7:
        unit = units.most_common(1)[0][0] if units else None
        return AttrSpec(key=norm_key, section="attributes", kind="number", unit=unit, tolerance=0.02, weight=0.6)

    return AttrSpec(key=norm_key, section="attributes", kind="string", weight=0.5)


def suggest_ontology_additions(
    storage: Any,
    category: str | None = None,
    *,
    min_seen: int = 3,
    limit: int = 20,
) -> list[OntologySuggestion]:
    """Scan stored ``extra`` fields from *storage* and propose new ontology attributes."""
    known = set(ATTRS.keys()) | IDENTITY_STOP_KEYS | UI_AND_BOILERPLATE_STOP_KEYS
    if category:
        known |= set(spec_index(category).keys())

    # Collect (cat, norm_key) -> values + domains
    counts: Counter[tuple[str | None, str]] = Counter()
    values_map: dict[tuple[str | None, str], list[str]] = defaultdict(list)
    domains_map: dict[tuple[str | None, str], set[str]] = defaultdict(set)

    rows: Iterable[Any] = ()
    if hasattr(storage, "iter_extra_observations") and callable(storage.iter_extra_observations):
        rows = storage.iter_extra_observations(category=category)
    elif hasattr(storage, "get_extra_key_stats") and callable(storage.get_extra_key_stats):
        extracted = []
        for st in storage.get_extra_key_stats(category=category, min_seen=1):
            extracted.append({
                "category": getattr(st, "category", category),
                "key": getattr(st, "normalized_key", None) or getattr(st, "raw_key", ""),
                "values": [
                    s.get("value") if isinstance(s, Mapping) else s
                    for s in (getattr(st, "sample_values", None) or [])
                ],
                "domains": [],
                "count": int(getattr(st, "seen_count", 1) or 1),
            })
        rows = extracted
    elif hasattr(storage, "list_runs") and callable(storage.list_runs):
        extracted: list[dict[str, Any]] = []
        for run in storage.list_runs():
            run_cat = run.get("category") if isinstance(run, Mapping) else getattr(run, "category", None)
            if category and run_cat != category:
                continue
            extra = run.get("extra") if isinstance(run, Mapping) else getattr(run, "extra", None)
            if not isinstance(extra, Mapping):
                continue
            for k, rf in extra.items():
                raws = rf.get("raw", []) if isinstance(rf, Mapping) else getattr(rf, "raw", [])
                srcs = rf.get("sources", []) if isinstance(rf, Mapping) else getattr(rf, "sources", [])
                doms = [
                    (s.get("url", "") if isinstance(s, Mapping) else getattr(s, "url", "")).split("/")[2]
                    for s in srcs
                    if "/" in (s.get("url", "") if isinstance(s, Mapping) else getattr(s, "url", ""))
                ]
                extracted.append({"category": run_cat, "key": k, "values": raws, "domains": doms})
        rows = extracted

    for row in rows:
        if isinstance(row, Mapping):
            rcat = row.get("category")
            rkey = str(row.get("key") or "")
            rvals = row.get("values") or row.get("raw") or []
            rdoms = row.get("domains") or []
            cnt = int(row.get("count", 1) or 1)
        else:
            continue
        norm = normalize_extra_key(rkey)
        if not norm or norm in known:
            continue
        bucket = (category or rcat, norm)
        counts[bucket] += cnt
        for v in rvals:
            sv = str(v).strip()
            if sv and len(values_map[bucket]) < 20:
                values_map[bucket].append(sv)
        for d in rdoms:
            if d:
                domains_map[bucket].add(str(d))

    suggestions: list[OntologySuggestion] = []
    for (cat_id, norm_key), seen in counts.most_common():
        if seen < min_seen:
            continue
        sample_vals = values_map[(cat_id, norm_key)]
        spec = infer_extra_spec(norm_key, sample_vals)
        suggestions.append(
            OntologySuggestion(
                key=norm_key,
                category=cat_id,
                seen_count=seen,
                domain_count=len(domains_map[(cat_id, norm_key)]),
                inferred_kind=spec.kind,
                inferred_unit=spec.unit,
                sample_values=sample_vals[:5],
                suggested_spec={
                    "key": spec.key,
                    "section": "attributes",
                    "kind": spec.kind,
                    "unit": spec.unit,
                    "synonyms": [norm_key.replace("_", " ")],
                    "weight": spec.weight,
                },
            )
        )
        if len(suggestions) >= limit:
            break
    return suggestions
