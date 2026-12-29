"""Barcode API JSON extractor (OpenProductsFacts / OpenFoodFacts / UPCitemdb)."""
from __future__ import annotations

import json
from typing import Any

from ..gtin import normalize_gtin


def is_barcode_response(data: Any) -> bool:
    if not isinstance(data, dict):
        return False
    if data.get("status") == 1 and isinstance(data.get("product"), dict):
        return True
    if data.get("code") == "OK" and isinstance(data.get("items"), list):
        return True
    return False


def _add_gtin(val: Any, gtins: list[str]) -> None:
    if val is None:
        return
    g = normalize_gtin(str(val))
    if g and g not in gtins:
        gtins.append(g)


def _add_image(val: Any, images: list[str]) -> None:
    if isinstance(val, str):
        u = val.strip()
        if u.startswith(("http://", "https://")) and u not in images:
            images.append(u)


def _extract_opf(data: dict[str, Any]) -> dict[str, Any]:
    product = data.get("product") or {}
    idn: dict[str, Any] = {}
    raw_fields: dict[str, str] = {}
    images: list[str] = []

    brand = product.get("brands") or product.get("brand")
    if isinstance(brand, str) and brand.strip():
        idn["brand"] = brand.strip()

    name = product.get("product_name") or product.get("product_name_en") or product.get("generic_name")
    if isinstance(name, str) and name.strip():
        idn["name"] = name.strip()

    model = product.get("model")
    if isinstance(model, str) and model.strip():
        idn["model"] = model.strip()

    mpn = product.get("mpn") or product.get("part_number")
    if isinstance(mpn, str) and mpn.strip():
        idn["mpn"] = mpn.strip()

    gtins: list[str] = []
    _add_gtin(data.get("code"), gtins)
    _add_gtin(product.get("code"), gtins)
    _add_gtin(product.get("ean"), gtins)
    if gtins:
        idn["gtins"] = gtins

    for key in ("weight", "net_weight", "product_quantity"):
        val = product.get(key)
        if val not in (None, "") and "weight" not in raw_fields:
            raw_fields["weight"] = str(val).strip()
            break

    for key in ("quantity", "color", "dimensions", "length", "width", "height"):
        val = product.get(key)
        if val not in (None, ""):
            raw_fields[key] = str(val).strip()

    for key in ("image_url", "image_front_url", "image_front_small_url"):
        _add_image(product.get(key), images)

    lines = _render_lines(idn, raw_fields)
    return {
        "identity": idn,
        "raw_fields": raw_fields,
        "offers": [],
        "images": images,
        "kind": "Product",
        "extractor": "barcode_json",
        "rendered_text": "\n".join(lines),
    }


def _extract_upcitemdb(data: dict[str, Any]) -> dict[str, Any]:
    items = data.get("items") or []
    item = items[0] if items and isinstance(items[0], dict) else {}

    idn: dict[str, Any] = {}
    raw_fields: dict[str, str] = {}
    images: list[str] = []
    offers: list[dict[str, Any]] = []

    brand = item.get("brand")
    if isinstance(brand, str) and brand.strip():
        idn["brand"] = brand.strip()

    title = item.get("title")
    if isinstance(title, str) and title.strip():
        idn["name"] = title.strip()

    model = item.get("model")
    if isinstance(model, str) and model.strip():
        idn["model"] = model.strip()

    mpn = item.get("mpn") or item.get("elid")
    if isinstance(mpn, str) and mpn.strip():
        idn["mpn"] = mpn.strip()

    gtins: list[str] = []
    for k in ("ean", "upc", "gtin"):
        _add_gtin(item.get(k), gtins)
    if gtins:
        idn["gtins"] = gtins

    for k in ("weight", "color", "dimension", "dimensions", "length", "width", "height", "size", "quantity"):
        val = item.get(k)
        if val not in (None, ""):
            field = "dimensions" if k == "dimension" else k
            if field not in raw_fields:
                raw_fields[field] = str(val).strip()

    raw_images = item.get("images")
    if isinstance(raw_images, list):
        for img in raw_images:
            _add_image(img, images)

    raw_offers = item.get("offers")
    if isinstance(raw_offers, list):
        for o in raw_offers:
            if not isinstance(o, dict) or o.get("price") is None:
                continue
            try:
                price = float(str(o["price"]).replace(",", "."))
            except ValueError:
                continue
            offers.append({
                "price": price,
                "currency": o.get("currency"),
                "availability": o.get("availability"),
                "seller": o.get("merchant") or o.get("seller"),
            })

    lines = _render_lines(idn, raw_fields)
    return {
        "identity": idn,
        "raw_fields": raw_fields,
        "offers": offers,
        "images": images,
        "kind": "Product",
        "extractor": "barcode_json",
        "rendered_text": "\n".join(lines),
    }


def _render_lines(idn: dict[str, Any], raw_fields: dict[str, str]) -> list[str]:
    lines: list[str] = []
    if idn.get("name"):
        lines.append(str(idn["name"]))
    if idn.get("brand"):
        lines.append(f"Brand: {idn['brand']}")
    if idn.get("model"):
        lines.append(f"Model: {idn['model']}")
    if idn.get("mpn"):
        lines.append(f"MPN: {idn['mpn']}")
    for g in idn.get("gtins", []):
        lines.append(f"GTIN: {g}")
    for k, v in raw_fields.items():
        lines.append(f"{k}: {v}")
    return lines


def extract_barcode_dict(data: dict[str, Any]) -> dict[str, Any]:
    if data.get("status") == 1 and isinstance(data.get("product"), dict):
        return _extract_opf(data)
    return _extract_upcitemdb(data)


def extract_barcode(raw_json: str) -> dict[str, Any]:
    data = json.loads(raw_json.lstrip("\ufeff"))
    return extract_barcode_dict(data)
