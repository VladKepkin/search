"""Structured extractors: JSON-LD schema.org/Product + Offer, OpenGraph. Highest extractor confidence."""
from __future__ import annotations

import json
import re
from typing import Any

from selectolax.parser import HTMLParser

from ..gtin import normalize_gtin


def _iter_jsonld(tree: HTMLParser):
    for node in tree.css('script[type="application/ld+json"]'):
        try:
            data = json.loads(node.text())
        except json.JSONDecodeError:
            continue
        stack = [data]
        while stack:
            d = stack.pop()
            if isinstance(d, list):
                stack.extend(d)
            elif isinstance(d, dict):
                yield d
                for v in d.values():
                    if isinstance(v, (dict, list)):
                        stack.append(v)


def _qv(x: Any) -> str | None:
    """schema.org QuantitativeValue or plain -> 'value unit' string."""
    if x is None:
        return None
    if isinstance(x, dict):
        v, u = x.get("value"), x.get("unitCode") or x.get("unitText")
        return f"{v} {u or ''}".strip() if v is not None else None
    return str(x)


def extract_structured(html: str | None) -> dict[str, Any]:
    """Returns {'identity': {...}, 'raw_fields': {key: raw_string}, 'offers': [...], 'images': [...]}"""
    out: dict[str, Any] = {"identity": {}, "raw_fields": {}, "offers": [], "images": [], "kind": None}
    if not html:
        return out
    tree = HTMLParser(html)
    for d in _iter_jsonld(tree):
        t = d.get("@type")
        types = t if isinstance(t, list) else [t]
        if "Product" in types:
            out["kind"] = "Product"
            idn = out["identity"]
            brand = d.get("brand")
            idn["brand"] = brand.get("name") if isinstance(brand, dict) else brand
            manu = d.get("manufacturer")
            idn["manufacturer"] = manu.get("name") if isinstance(manu, dict) else manu
            idn["name"] = d.get("name")
            idn["model"] = _qv(d.get("model"))
            idn["mpn"] = d.get("mpn")
            idn["sku"] = d.get("sku")
            for k in ("gtin", "gtin8", "gtin12", "gtin13", "gtin14"):
                if d.get(k):
                    g = normalize_gtin(str(d[k]))
                    if g:
                        idn.setdefault("gtins", []).append(g)
            if d.get("color"):
                out["raw_fields"]["color"] = str(d["color"])
            if d.get("weight"):
                out["raw_fields"]["weight"] = _qv(d["weight"])
            for k in ("width", "height", "depth"):
                if d.get(k):
                    out["raw_fields"]["length" if k == "depth" else k] = _qv(d[k])
            for prop in d.get("additionalProperty", []) or []:
                if isinstance(prop, dict) and prop.get("name") and prop.get("value") is not None:
                    out["raw_fields"][str(prop["name"])] = _qv(prop.get("value")) + (f" {prop['unitText']}" if prop.get("unitText") else "")
            imgs = d.get("image")
            out["images"] += [imgs] if isinstance(imgs, str) else list(imgs or [])
            offers = d.get("offers")
            for o in (offers if isinstance(offers, list) else [offers] if offers else []):
                if isinstance(o, dict) and o.get("price") is not None:
                    try:
                        price = float(str(o["price"]).replace(",", "."))
                    except ValueError:
                        continue
                    out["offers"].append({"price": price, "currency": o.get("priceCurrency"), "availability": (o.get("availability") or "").split("/")[-1],
                                          "seller": (o.get("seller") or {}).get("name") if isinstance(o.get("seller"), dict) else o.get("seller")})
    for m in tree.css('meta[property^="og:"], meta[property^="product:"]'):
        p, c = m.attributes.get("property", ""), m.attributes.get("content", "")
        if p == "og:title" and not out["identity"].get("name"):
            out["identity"]["name"] = c
        if p == "product:retailer_item_id":
            out["identity"].setdefault("sku", c)
    return out


def page_kind(html: str | None, text: str, *, structured: dict[str, Any] | None = None) -> str:
    """'product' | 'listing' | 'document' | 'other' — used for page specificity weighting."""
    if structured is not None and structured.get("kind") == "Product":
        return "product"
    if html is None:
        return "document"
    st = structured if structured is not None else extract_structured(html)
    if st.get("kind") == "Product":
        return "product"
    if len(re.findall(r"(?i)add to (cart|basket)|купити|в кошик|in den warenkorb", text)) > 3:
        return "listing"
    return "other"


def generic_json_to_text(data: Any, *, max_depth: int = 5, max_lines: int = 400) -> str:
    """Flatten arbitrary JSON into 'key: value' lines for fallback extraction."""
    lines: list[str] = []

    def _walk(node: Any, prefix: str, depth: int) -> None:
        if len(lines) >= max_lines or depth > max_depth:
            return
        if isinstance(node, dict):
            for k, v in node.items():
                if len(lines) >= max_lines:
                    return
                key = f"{prefix}.{k}" if prefix else str(k)
                if isinstance(v, (dict, list)):
                    _walk(v, key, depth + 1)
                elif v is not None and str(v).strip():
                    lines.append(f"{key}: {str(v).strip()}")
        elif isinstance(node, list):
            for i, item in enumerate(node):
                if len(lines) >= max_lines:
                    return
                if isinstance(item, (dict, list)):
                    _walk(item, f"{prefix}[{i}]" if prefix else f"[{i}]", depth + 1)
                elif item is not None and str(item).strip():
                    key = prefix or f"[{i}]"
                    lines.append(f"{key}: {str(item).strip()}")
        elif node is not None and str(node).strip():
            lines.append(f"{prefix}: {str(node).strip()}" if prefix else str(node).strip())

    _walk(data, "", 0)
    return "\n".join(lines[:max_lines])


def render_json_page(data: Any) -> str:
    """Render recognized structured JSON payloads to grounded text, or flatten generic JSON."""
    from .barcode import extract_barcode_dict, is_barcode_response
    from .icecat import extract_icecat_dict, is_icecat_response
    from .wikidata import extract_wikidata_dict, is_wikidata_entity

    if is_wikidata_entity(data):
        return extract_wikidata_dict(data).get("rendered_text", "")
    if is_icecat_response(data):
        return extract_icecat_dict(data).get("rendered_text", "")
    if is_barcode_response(data):
        return extract_barcode_dict(data).get("rendered_text", "")
    return generic_json_to_text(data)


def extract_structured_json(raw_json: str | None) -> dict[str, Any]:
    """Parse raw JSON and route to wikidata -> icecat -> barcode -> generic fallback."""
    from .barcode import extract_barcode_dict, is_barcode_response
    from .icecat import extract_icecat_dict, is_icecat_response
    from .wikidata import extract_wikidata_dict, is_wikidata_entity

    empty: dict[str, Any] = {"identity": {}, "raw_fields": {}, "offers": [], "images": [], "kind": None}
    if not raw_json:
        return empty
    try:
        data = json.loads(raw_json.lstrip("\ufeff"))
    except (json.JSONDecodeError, TypeError):
        return empty
    if is_wikidata_entity(data):
        return extract_wikidata_dict(data)
    if is_icecat_response(data):
        return extract_icecat_dict(data)
    if is_barcode_response(data):
        return extract_barcode_dict(data)
    return {
        "identity": {},
        "raw_fields": {},
        "offers": [],
        "images": [],
        "kind": None,
        "extractor": "generic_json",
        "rendered_text": generic_json_to_text(data),
    }
