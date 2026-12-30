"""Barcode recovery from product images (EAN/UPC/ITF/Code128/GS1 DataBar)."""
from __future__ import annotations

import asyncio
import io
import re
from typing import TYPE_CHECKING

from ..gtin import normalize_gtin

if TYPE_CHECKING:
    from ..fetch import Fetcher

_ALLOWED_FORMATS: frozenset[str] = frozenset({
    "ean13",
    "ean8",
    "upca",
    "upce",
    "itf",
    "itf14",
    "i25",
    "code128",
    "databar",
    "databarexpanded",
    "gs1databar",
})

_GS1_AI01_RE = re.compile(r"\(01\)\s*(\d{14})")
_PLAIN_GTIN_RE = re.compile(r"^[\d\s\-]{8,18}$")


def barcode_image_available() -> bool:
    """Return True if Pillow and at least one barcode decoder backend (zxingcpp or pyzbar) are importable."""
    try:
        from PIL import Image  # noqa: F401
    except (ImportError, OSError):
        return False
    for mod in ("zxingcpp", "pyzbar.pyzbar"):
        try:
            __import__(mod)
            return True
        except (ImportError, OSError):
            continue
    return False


def _norm_format(fmt: object) -> str:
    return re.sub(r"[^a-z0-9]", "", str(fmt or "").lower())


def _candidate_to_gtin(raw_text: str) -> str | None:
    if not raw_text:
        return None
    s = raw_text.strip()
    low = s.lower()
    if "://" in low or "www." in low:
        return None
    m = _GS1_AI01_RE.search(s)
    if m:
        return normalize_gtin(m.group(1))
    if _PLAIN_GTIN_RE.match(s):
        return normalize_gtin(s)
    return None


def extract_gtins_from_image_bytes(data: bytes) -> list[str]:
    """Decode allowed 1D/GS1 barcodes from raw image bytes and return normalized GTINs."""
    if not data:
        return []
    try:
        from PIL import Image
    except (ImportError, OSError):
        return []

    try:
        with Image.open(io.BytesIO(data)) as img:
            rgb = img.convert("RGB")
    except Exception:
        return []

    found: list[str] = []

    def _add(fmt: object, text: object) -> None:
        if _norm_format(fmt) not in _ALLOWED_FORMATS:
            return
        g = _candidate_to_gtin(str(text or ""))
        if g and g not in found:
            found.append(g)

    try:
        import zxingcpp
    except (ImportError, OSError):
        zxingcpp = None  # type: ignore[assignment]

    if zxingcpp is not None:
        try:
            for bc in zxingcpp.read_barcodes(rgb):
                fmt_name = getattr(getattr(bc, "format", None), "name", getattr(bc, "format", ""))
                _add(fmt_name, getattr(bc, "text", ""))
        except Exception:
            return []
        return found

    try:
        from pyzbar.pyzbar import decode as pyzbar_decode
    except (ImportError, OSError):
        return []

    try:
        for bc in pyzbar_decode(rgb):
            raw = getattr(bc, "data", b"")
            text = raw.decode("utf-8", errors="ignore") if isinstance(raw, (bytes, bytearray)) else str(raw)
            _add(getattr(bc, "type", ""), text)
    except Exception:
        return []
    return found


async def recover_gtins_from_images(
    image_urls: list[str],
    fetcher: Fetcher,
    *,
    max_images: int = 3,
    max_bytes: int = 5 * 1024 * 1024,
) -> list[tuple[str, str]]:
    """Fetch up to max_images unique image URLs and recover (gtin, image_url) pairs."""
    if max_images <= 0 or not image_urls:
        return []
    seen_urls: set[str] = set()
    uniq_urls: list[str] = []
    for u in image_urls:
        s = (u or "").strip()
        if not s or s in seen_urls:
            continue
        seen_urls.add(s)
        uniq_urls.append(s)
        if len(uniq_urls) >= max_images:
            break

    out: list[tuple[str, str]] = []
    seen_gtins: set[str] = set()
    for url in uniq_urls:
        data = await fetcher.fetch_bytes(url, max_bytes=max_bytes, allowed_mime_prefix="image/")
        if not data:
            continue
        gtins = await asyncio.to_thread(extract_gtins_from_image_bytes, data)
        for g in gtins:
            if g not in seen_gtins:
                seen_gtins.add(g)
                out.append((g, url))
    return out
