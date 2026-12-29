"""Wikidata wbgetentities JSON extractor."""
from __future__ import annotations

import json
import re
from typing import Any
from urllib.parse import quote

from ..gtin import normalize_gtin

WIKIDATA_UNITS: dict[str, str] = {
    "Q11570": "kg",
    "Q41803": "g",
    "Q100995": "lb",
    "Q48013": "oz",
    "Q174789": "mm",
    "Q174728": "cm",
    "Q11573": "m",
    "Q218593": "in",
    "Q25250": "V",
    "Q215571": "Nm",
    "Q25236": "W",
    "Q212120": "Ah",
    "Q5195628": "mAh",
}

KNOWN_BRAND_QIDS: dict[str, str] = {
    "Q234021": "Bosch",
    "Q312": "Apple",
    "Q20718": "Samsung",
    "Q1636958": "Xiaomi",
    "Q1145717": "Makita",
    "Q1181506": "DeWalt",
    "Q81230": "Siemens",
    "Q679305": "Fluke",
    "Q375303": "SKF",
    "Q41187": "Sony",
    "Q159457": "Philips",
    "Q161714": "LG",
    "Q19616": "Dell",
    "Q14799": "Lenovo",
    "Q80978": "HP",
    "Q152864": "Asus",
    "Q95": "Google",
}

_LANG_PRIORITY: tuple[str, ...] = ("en", "mul", "de", "uk")
_QID_RE = re.compile(r"^Q\d+$")
_QUANTITY_PROPS: dict[str, str] = {
    "P2067": "weight",
    "P2043": "length",
    "P2049": "width",
    "P2048": "height",
}


def is_wikidata_entity(data: Any) -> bool:
    if not isinstance(data, dict):
        return False
    entities = data.get("entities")
    if not isinstance(entities, dict) or not entities:
        return False
    first = next(iter(entities.values()))
    if not isinstance(first, dict):
        return False
    return bool({"claims", "labels", "descriptions"} & set(first.keys()))


def _pick_lang_value(mapping: Any) -> str | None:
    if not isinstance(mapping, dict) or not mapping:
        return None
    for lang in _LANG_PRIORITY:
        entry = mapping.get(lang)
        if isinstance(entry, dict) and entry.get("value"):
            return str(entry["value"]).strip()
        if isinstance(entry, str) and entry.strip():
            return entry.strip()
    for entry in mapping.values():
        if isinstance(entry, dict) and entry.get("value"):
            return str(entry["value"]).strip()
        if isinstance(entry, str) and entry.strip():
            return entry.strip()
    return None


def _active_claims(claims: dict[str, Any], prop: str) -> list[dict[str, Any]]:
    raw = claims.get(prop)
    if not isinstance(raw, list):
        return []
    valid: list[dict[str, Any]] = []
    for st in raw:
        if not isinstance(st, dict):
            continue
        if st.get("rank") == "deprecated":
            continue
        snak = st.get("mainsnak")
        if not isinstance(snak, dict) or snak.get("snaktype") != "value":
            continue
        if not isinstance(snak.get("datavalue"), dict):
            continue
        valid.append(st)
    preferred = [st for st in valid if st.get("rank") == "preferred"]
    return preferred if preferred else valid


def _resolve_entity_label(value: dict[str, Any], entities: dict[str, Any]) -> tuple[str | None, str | None]:
    qid = value.get("id")
    qid_str = str(qid).strip() if isinstance(qid, str) and _QID_RE.match(qid.strip()) else None

    label = value.get("label")
    if isinstance(label, str) and label.strip() and not _QID_RE.match(label.strip()):
        return label.strip(), qid_str

    if qid_str:
        other = entities.get(qid_str)
        if isinstance(other, dict):
            resolved = _pick_lang_value(other.get("labels"))
            if resolved and not _QID_RE.match(resolved):
                return resolved, qid_str
        known = KNOWN_BRAND_QIDS.get(qid_str)
        if known:
            return known, qid_str

    return None, qid_str


def extract_wikidata_dict(data: dict[str, Any]) -> dict[str, Any]:
    entities = data.get("entities") if isinstance(data.get("entities"), dict) else {}
    entity = next(iter(entities.values()), {}) if entities else {}
    if not isinstance(entity, dict):
        entity = {}

    claims = entity.get("claims") if isinstance(entity.get("claims"), dict) else {}
    idn: dict[str, Any] = {}
    raw_fields: dict[str, str] = {}
    images: list[str] = []

    label = _pick_lang_value(entity.get("labels"))
    description = _pick_lang_value(entity.get("descriptions"))
    if label:
        idn["name"] = label

    # GTIN (P3962)
    gtins: list[str] = []
    for st in _active_claims(claims, "P3962"):
        val = st["mainsnak"]["datavalue"].get("value")
        if val is None:
            continue
        g = normalize_gtin(str(val))
        if g and g not in gtins:
            gtins.append(g)
    if gtins:
        idn["gtins"] = gtins

    # MPN / catalog code (P528)
    for st in _active_claims(claims, "P528"):
        val = st["mainsnak"]["datavalue"].get("value")
        if isinstance(val, str) and val.strip():
            idn.setdefault("mpn", val.strip())
            break

    # Manufacturer (P176) and Brand (P1716)
    brand_qid: str | None = None
    for prop, key in (("P176", "manufacturer"), ("P1716", "brand")):
        for st in _active_claims(claims, prop):
            dv = st["mainsnak"]["datavalue"]
            val = dv.get("value")
            if isinstance(val, dict):
                resolved, qid = _resolve_entity_label(val, entities)
                if qid and brand_qid is None:
                    brand_qid = qid
                if resolved and not _QID_RE.match(resolved):
                    idn.setdefault(key, resolved)
                    break
            elif isinstance(val, str) and val.strip():
                s = val.strip()
                if _QID_RE.match(s):
                    if brand_qid is None:
                        brand_qid = s
                    other = entities.get(s)
                    resolved = _pick_lang_value(other.get("labels")) if isinstance(other, dict) else None
                    resolved = resolved or KNOWN_BRAND_QIDS.get(s)
                    if resolved and not _QID_RE.match(resolved):
                        idn.setdefault(key, resolved)
                        break
                else:
                    idn.setdefault(key, s)
                    break

    if brand_qid:
        idn["brand_qid"] = brand_qid
    if not idn.get("brand") and idn.get("manufacturer"):
        idn["brand"] = idn["manufacturer"]

    # Quantities: weight, length, width, height
    for prop, field in _QUANTITY_PROPS.items():
        if field in raw_fields:
            continue
        for st in _active_claims(claims, prop):
            dv = st["mainsnak"]["datavalue"]
            val = dv.get("value")
            if not isinstance(val, dict):
                continue
            amount_raw = val.get("amount")
            unit_uri = val.get("unit")
            if amount_raw is None or not isinstance(unit_uri, str):
                continue
            unit_qid = unit_uri.rsplit("/", 1)[-1]
            unit = WIKIDATA_UNITS.get(unit_qid)
            if not unit:
                continue
            amount = str(amount_raw).strip().lstrip("+")
            if amount:
                raw_fields[field] = f"{amount} {unit}"
                break

    # Images (P18)
    for st in _active_claims(claims, "P18"):
        val = st["mainsnak"]["datavalue"].get("value")
        if isinstance(val, str) and val.strip():
            filename = val.strip().replace(" ", "_")
            url = f"https://commons.wikimedia.org/wiki/Special:FilePath/{quote(filename, safe='._-()')}"
            if url not in images:
                images.append(url)

    lines: list[str] = []
    title = label or idn.get("name")
    if title:
        lines.append(str(title))
    if idn.get("brand"):
        lines.append(f"Brand: {idn['brand']}")
    if idn.get("manufacturer"):
        lines.append(f"Manufacturer: {idn['manufacturer']}")
    if idn.get("mpn"):
        lines.append(f"MPN: {idn['mpn']}")
    for g in idn.get("gtins", []):
        lines.append(f"GTIN: {g}")
    if description:
        lines.append(f"Description: {description}")
    for k, v in raw_fields.items():
        lines.append(f"{k}: {v}")

    return {
        "identity": idn,
        "raw_fields": raw_fields,
        "offers": [],
        "images": images,
        "kind": "Product",
        "extractor": "wikidata_json",
        "rendered_text": "\n".join(lines),
    }


def extract_wikidata(raw_json: str) -> dict[str, Any]:
    data = json.loads(raw_json.lstrip("\ufeff"))
    return extract_wikidata_dict(data)
