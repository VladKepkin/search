"""Icecat JSON API extractor."""
from __future__ import annotations

import json
import re
from typing import Any

from ..gtin import normalize_gtin

_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_PURE_NUM_RE = re.compile(r"^[-+]?\d+(?:[.,]\d+)?$")


def is_icecat_response(data: Any) -> bool:
    if not isinstance(data, dict):
        return False
    payload = data.get("data") if isinstance(data.get("data"), dict) else data
    return isinstance(payload.get("GeneralInfo"), dict) or isinstance(payload.get("FeaturesGroups"), list)


def _clean_text(s: str) -> str:
    s = _TAG_RE.sub(" ", s)
    return _WS_RE.sub(" ", s).strip()


def _extract_lang_value(node: Any) -> str | None:
    if node is None:
        return None
    if isinstance(node, str):
        cleaned = _clean_text(node)
        return cleaned or None
    if isinstance(node, dict):
        for key in ("Value", "_"):
            val = node.get(key)
            if val is not None:
                cleaned = _clean_text(str(val))
                if cleaned:
                    return cleaned
        return None
    if isinstance(node, list):
        en_val: str | None = None
        first_val: str | None = None
        for item in node:
            if not isinstance(item, dict):
                continue
            val = item.get("Value") if item.get("Value") is not None else item.get("_")
            if val is None:
                continue
            cleaned = _clean_text(str(val))
            if not cleaned:
                continue
            if first_val is None:
                first_val = cleaned
            lang = str(item.get("Language") or item.get("lang") or "").upper()
            if lang == "EN" and en_val is None:
                en_val = cleaned
        return en_val or first_val
    cleaned = _clean_text(str(node))
    return cleaned or None


def _extract_unit_sign(measure: Any) -> str | None:
    if not isinstance(measure, dict):
        return None
    signs = measure.get("Signs")
    sign = _extract_lang_value(signs)
    if sign:
        return sign
    raw_sign = measure.get("Sign")
    if isinstance(raw_sign, str) and raw_sign.strip():
        return raw_sign.strip()
    return None


def _collect_gtins(node: Any, out: list[str]) -> None:
    if node is None:
        return
    if isinstance(node, (str, int)):
        g = normalize_gtin(str(node))
        if g and g not in out:
            out.append(g)
        return
    if isinstance(node, dict):
        for v in node.values():
            _collect_gtins(v, out)
        return
    if isinstance(node, list):
        for item in node:
            _collect_gtins(item, out)


def _add_image_url(url: Any, images: list[str]) -> None:
    if isinstance(url, str):
        u = url.strip()
        if u.startswith(("http://", "https://")) and u not in images:
            images.append(u)


def _extract_images(payload: dict[str, Any]) -> list[str]:
    images: list[str] = []
    priority = ("HighPic", "Pic", "Pic500x500", "LowPic")

    for gallery_key in ("ImageGallery", "Gallery"):
        gallery = payload.get(gallery_key)
        if not isinstance(gallery, list):
            continue
        for item in gallery:
            if not isinstance(item, dict):
                continue
            for key in priority:
                if item.get(key):
                    _add_image_url(item[key], images)
                    break

    img_obj = payload.get("Image")
    if isinstance(img_obj, dict):
        for key in priority:
            if img_obj.get(key):
                _add_image_url(img_obj[key], images)
                break
    elif isinstance(img_obj, list):
        for item in img_obj:
            if isinstance(item, dict):
                for key in priority:
                    if item.get(key):
                        _add_image_url(item[key], images)
                        break

    return images


def _format_feature_value(feat: dict[str, Any], sign: str | None) -> str | None:
    raw_val: Any = None
    for key in ("PresentationValue", "LocalizedValue", "Value"):
        candidate = feat.get(key)
        if candidate is None:
            continue
        text = _extract_lang_value(candidate) if isinstance(candidate, (dict, list)) else _clean_text(str(candidate))
        if text:
            raw_val = text
            break
    if not raw_val:
        return None
    if raw_val == "Y":
        return "Yes"
    if raw_val == "N":
        return "No"
    if sign:
        if _PURE_NUM_RE.match(raw_val):
            return f"{raw_val} {sign}"
        if not raw_val.lower().endswith(sign.lower()):
            return f"{raw_val} {sign}"
    return raw_val


def extract_icecat_dict(data: dict[str, Any]) -> dict[str, Any]:
    payload = data.get("data") if isinstance(data.get("data"), dict) else data
    gi = payload.get("GeneralInfo") if isinstance(payload.get("GeneralInfo"), dict) else {}

    idn: dict[str, Any] = {}
    raw_fields: dict[str, str] = {}

    brand = gi.get("Brand")
    if not brand and isinstance(gi.get("BrandInfo"), dict):
        brand = gi["BrandInfo"].get("BrandName")
    if isinstance(brand, str) and brand.strip():
        idn["brand"] = brand.strip()

    model = gi.get("ProductName")
    if isinstance(model, str) and model.strip():
        idn["model"] = model.strip()

    title = gi.get("Title")
    if isinstance(title, str) and title.strip():
        idn["name"] = title.strip()
    elif idn.get("brand") or idn.get("model"):
        idn["name"] = " ".join(p for p in (idn.get("brand"), idn.get("model")) if p)

    mpn = gi.get("BrandPartCode") or gi.get("ProductCode") or gi.get("PartCode")
    if isinstance(mpn, str) and mpn.strip():
        idn["mpn"] = mpn.strip()

    gtins: list[str] = []
    _collect_gtins(payload.get("EAN_UPC"), gtins)
    _collect_gtins(gi.get("GTIN"), gtins)
    if gtins:
        idn["gtins"] = gtins

    images = _extract_images(payload)

    groups = payload.get("FeaturesGroups")
    if isinstance(groups, list):
        for group in groups:
            if not isinstance(group, dict):
                continue
            fg_info = group.get("FeatureGroup")
            gname = ""
            if isinstance(fg_info, dict):
                gname = _extract_lang_value(fg_info.get("Name")) or ""
            elif isinstance(group.get("Name"), (str, dict, list)):
                gname = _extract_lang_value(group.get("Name")) or ""
            is_pkg = "packag" in gname.lower()

            features = group.get("Features")
            if not isinstance(features, list):
                continue
            for feat in features:
                if not isinstance(feat, dict):
                    continue
                f_info = feat.get("Feature") if isinstance(feat.get("Feature"), dict) else {}
                fname = _extract_lang_value(f_info.get("Name"))
                if not fname:
                    continue
                if is_pkg and "packag" not in fname.lower():
                    fname = f"Package {fname}"
                if fname in raw_fields:
                    continue
                sign = _extract_unit_sign(f_info.get("Measure"))
                fval = _format_feature_value(feat, sign)
                if fval is not None:
                    raw_fields[fname] = fval

    lines: list[str] = []
    if idn.get("name"):
        lines.append(str(idn["name"]))
    if idn.get("brand"):
        lines.append(f"Brand: {idn['brand']}")
    if idn.get("model"):
        lines.append(f"ProductName: {idn['model']}")
    if idn.get("mpn"):
        lines.append(f"MPN: {idn['mpn']}")
    for g in idn.get("gtins", []):
        lines.append(f"GTIN: {g}")
    for k, v in raw_fields.items():
        lines.append(f"{k}: {v}")

    return {
        "identity": idn,
        "raw_fields": raw_fields,
        "offers": [],
        "images": images,
        "kind": "Product",
        "extractor": "icecat_json",
        "rendered_text": "\n".join(lines),
    }


def extract_icecat(raw_json: str) -> dict[str, Any]:
    data = json.loads(raw_json.lstrip("\ufeff"))
    return extract_icecat_dict(data)
