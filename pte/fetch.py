"""Fetcher: httpx/curl_cffi with content-addressed disk cache, per-domain concurrency, offline mode, PDF/HTML/JSON extraction."""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import tempfile
import time
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable
from urllib.parse import urlsplit, urlunsplit

import httpx
from selectolax.parser import HTMLParser

from .extract.pdf import PdfEngine, extract_pdf_text_async, pdf_to_text
from .extract.structured import render_json_page
from .models import Page, now_iso

__all__ = [
    "UA",
    "TRACKING",
    "DEFAULT_CACHE_TTL",
    "normalize_url",
    "domain_of",
    "html_to_text",
    "pdf_to_text",
    "extract_pdf_text_async",
    "detect_challenge",
    "extract_embedded_json_text",
    "needs_js_render",
    "JSRenderer",
    "PlaywrightRenderer",
    "Fetcher",
]

UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36 PTE/0.1"
TRACKING = {"utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content", "fbclid", "gclid", "ref", "tag"}
DEFAULT_CACHE_TTL: float | None = 7 * 86400
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_WAYBACK_RE = re.compile(r"^https?://web\.archive\.org/web/\d+(?:[a-z_]+)?/(https?://.+)$", re.I)

_RETRYABLE_STATUSES: frozenset[int] = frozenset({429, 502, 503, 504})

_CF_MARKERS = (
    "cf-browser-verification",
    "cdn-cgi/challenge-platform",
    "challenges.cloudflare.com/turnstile",
    "_cf_chl_opt",
    'id="cf-challenge-running"',
)
_CF_TITLES = ("just a moment", "attention required! | cloudflare")
_CAPTCHA_MARKERS = (
    "g-recaptcha",
    "google.com/recaptcha",
    "h-captcha",
    "js.hcaptcha.com",
    "captcha-delivery.com",
    "px-captcha",
    "geetest",
)
_WAF_MARKERS = (
    "access denied",
    "are you a human",
    "verify you are human",
    "robot or human",
    "pardon our interruption",
    "security check",
    "ddos-guard",
)

_SPA_MARKERS = (
    'id="root"',
    'id="__next"',
    'id="app"',
    'id="__nuxt"',
    "data-reactroot",
    "ng-version=",
    "<app-root",
)
_MODULE_SCRIPT_RE = re.compile(r"""<script[^>]+type=["']module["']""", re.I)
_TITLE_RE = re.compile(r"<title[^>]*>(.*?)</title>", re.I | re.S)

_EMBEDDED_JSON_SELECTORS = (
    "script#__NEXT_DATA__",
    "script#__NUXT_DATA__",
    'script[type="application/json"][id*="state" i]',
    'script[type="application/json"][data-hypernova-key]',
)
_EMBEDDED_JSON_MAX_BYTES = 2 * 1024 * 1024
_EMBEDDED_JSON_MAX_DEPTH = 10
_EMBEDDED_JSON_MAX_NODES = 4000
_EMBEDDED_JSON_MAX_LINES = 200

_IGNORED_JSON_KEYS = frozenset({
    "relatedproducts",
    "similarproducts",
    "recommendations",
    "crosssell",
    "upsell",
    "recentlyviewed",
    "navigation",
    "menu",
    "footer",
    "translations",
    "locales",
    "i18n",
    "breadcrumbs",
    "banners",
})

_SPEC_NAME_KEYS = ("name", "label", "key", "title")
_SPEC_VAL_KEYS = ("value", "val", "text")

_PRODUCT_SCALAR_KEYS = frozenset({
    "name",
    "title",
    "brand",
    "manufacturer",
    "model",
    "mpn",
    "sku",
    "gtin",
    "gtin8",
    "gtin12",
    "gtin13",
    "gtin14",
    "ean",
    "upc",
    "color",
    "colour",
    "weight",
    "netweight",
    "productweight",
    "length",
    "width",
    "height",
    "depth",
    "dimensions",
    "warranty",
    "voltage",
    "torque",
    "speed",
    "power",
    "capacity",
    "battery",
    "batterycapacity",
    "display",
    "displaysize",
    "screensize",
    "storage",
    "ram",
    "memory",
    "chipset",
    "processor",
    "countryoforigin",
    "motortype",
    "chuck",
    "chuckcapacity",
})


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as tf:
            tmp_path = tf.name
            tf.write(data)
            tf.flush()
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise


def _atomic_write_text(path: Path, text: str) -> None:
    _atomic_write_bytes(path, text.encode("utf-8"))


def normalize_url(url: str) -> str:
    p = urlsplit(url.strip())
    q = "&".join(kv for kv in p.query.split("&") if kv and kv.split("=")[0] not in TRACKING)
    return urlunsplit((p.scheme.lower(), p.netloc.lower(), p.path or "/", q, ""))


def _netloc_of(url: str) -> str:
    host = urlsplit(url).netloc.lower()
    return host[4:] if host.startswith("www.") else host


def domain_of(url: str) -> str:
    m = _WAYBACK_RE.match(url.strip())
    target = m.group(1) if m else url
    return _netloc_of(target)


def html_to_text(html: str) -> str:
    tree = HTMLParser(html)
    for sel in ("script", "style", "noscript", "svg", "nav", "footer", "header", "iframe"):
        for n in tree.css(sel):
            n.decompose()
    body = tree.body or tree.root
    if body is None:
        return ""
    # keep table structure readable: "key: value" lines
    for tr in body.css("tr"):
        cells = [c.text(separator=" ", strip=True) for c in tr.css("th, td")]
        if len(cells) >= 2:
            tr.replace_with(HTMLParser(f"<p>{cells[0]}: {' '.join(cells[1:])}</p>").body.child)
    for dt in body.css("dt"):
        dd = dt.next
        while dd is not None and dd.tag != "dd":
            dd = dd.next
        if dd is not None:
            dt.replace_with(HTMLParser(f"<p>{dt.text(strip=True)}: {dd.text(separator=' ', strip=True)}</p>").body.child)
            dd.decompose()
    text = body.text(separator="\n", strip=True)
    return re.sub(r"\n{2,}", "\n", text)


def _norm_headers(headers: Mapping[str, str] | None) -> dict[str, str]:
    if not headers:
        return {}
    return {str(k).lower(): str(v).strip().lower() for k, v in headers.items()}


def _parse_retry_after(header_val: str | None, max_wait: float) -> float | None:
    if not header_val:
        return None
    raw = header_val.strip()
    if not raw:
        return None
    try:
        delay = float(raw)
        return max(0.0, min(delay, max_wait))
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delay = (dt - datetime.now(timezone.utc)).total_seconds()
        return max(0.0, min(delay, max_wait))
    except (TypeError, ValueError, OverflowError):
        return None


def detect_challenge(status: int, html: str, headers: Mapping[str, str] | None = None) -> str | None:
    """Detect anti-bot/challenge/WAF responses without ever attempting to bypass them."""
    hdr = _norm_headers(headers)
    if hdr.get("cf-mitigated") == "challenge":
        return "cloudflare_challenge"
    if "x-datadome" in hdr and status in (401, 403, 429):
        return "datadome"

    low_html = (html or "").lower()
    title_m = _TITLE_RE.search(low_html)
    title = title_m.group(1).strip() if title_m else ""

    visible_text = ""
    if html and (len(html) < 80_000 or status >= 400):
        try:
            visible_text = html_to_text(html)
        except Exception:
            visible_text = ""
    vis_len = len(visible_text)

    if status != 200 or vis_len < 1500:
        if any(m in low_html for m in _CF_MARKERS) or any(t in title for t in _CF_TITLES):
            return "cloudflare_challenge"

    if status >= 400 or vis_len < 800:
        if any(m in low_html for m in _CAPTCHA_MARKERS):
            return "captcha"
        low_vis = visible_text.lower()
        hay = low_vis if low_vis else low_html
        if any(m in hay for m in _WAF_MARKERS) or any(m in title for m in _WAF_MARKERS):
            return "access_denied"

    if status == 403:
        return "http_403"
    if status == 451:
        return "http_451"
    return None


def _norm_json_key(key: str) -> str:
    return re.sub(r"[^a-z0-9]", "", key.lower())


def extract_embedded_json_text(html: str) -> str:
    """Extract grounded 'key: value' spec lines from hydrated SPA JSON script tags."""
    if not html:
        return ""
    tree = HTMLParser(html)
    lines: list[str] = []
    seen_lines: set[str] = set()
    nodes_visited = 0

    def _add_line(k: str, v: Any) -> None:
        if len(lines) >= _EMBEDDED_JSON_MAX_LINES:
            return
        if isinstance(v, bool):
            val = "true" if v else "false"
        elif isinstance(v, (int, float)):
            val = str(v)
        elif isinstance(v, str):
            val = re.sub(r"\s+", " ", v).strip()
            if not val or len(val) > 200:
                return
        else:
            return
        key = re.sub(r"\s+", " ", str(k)).strip()
        if not key or len(key) > 80:
            return
        line = f"{key}: {val}"
        if line not in seen_lines:
            seen_lines.add(line)
            lines.append(line)

    def _walk(node: Any, depth: int) -> None:
        nonlocal nodes_visited
        if depth > _EMBEDDED_JSON_MAX_DEPTH or nodes_visited >= _EMBEDDED_JSON_MAX_NODES or len(lines) >= _EMBEDDED_JSON_MAX_LINES:
            return
        nodes_visited += 1
        if isinstance(node, dict):
            # Check if this dict itself is a spec pair {name/label/key/title, value/val/text}
            name_val = None
            for nk in _SPEC_NAME_KEYS:
                if nk in node and isinstance(node[nk], str) and node[nk].strip():
                    name_val = node[nk]
                    break
            spec_val = None
            for vk in _SPEC_VAL_KEYS:
                if vk in node and isinstance(node[vk], (str, int, float, bool)):
                    spec_val = node[vk]
                    break
            if name_val is not None and spec_val is not None:
                unit = node.get("unit") or node.get("unitText")
                if isinstance(unit, str) and unit.strip() and unit.strip().lower() not in str(spec_val).lower():
                    _add_line(name_val, f"{spec_val} {unit.strip()}")
                else:
                    _add_line(name_val, spec_val)

            for k, v in node.items():
                if nodes_visited >= _EMBEDDED_JSON_MAX_NODES or len(lines) >= _EMBEDDED_JSON_MAX_LINES:
                    return
                kn = _norm_json_key(str(k))
                if kn in _IGNORED_JSON_KEYS:
                    continue
                if isinstance(v, (dict, list)):
                    _walk(v, depth + 1)
                elif kn in _PRODUCT_SCALAR_KEYS and v is not None:
                    _add_line(str(k), v)
        elif isinstance(node, list):
            for item in node:
                if nodes_visited >= _EMBEDDED_JSON_MAX_NODES or len(lines) >= _EMBEDDED_JSON_MAX_LINES:
                    return
                if isinstance(item, (dict, list)):
                    _walk(item, depth + 1)

    seen_nodes: set[int] = set()
    for sel in _EMBEDDED_JSON_SELECTORS:
        for script in tree.css(sel):
            nid = getattr(script, "mem_id", id(script))
            if nid in seen_nodes:
                continue
            seen_nodes.add(nid)
            raw = script.text() or ""
            if not raw.strip() or len(raw.encode("utf-8", errors="ignore")) > _EMBEDDED_JSON_MAX_BYTES:
                continue
            try:
                data = json.loads(raw)
            except (json.JSONDecodeError, ValueError):
                continue
            _walk(data, 0)
            if len(lines) >= _EMBEDDED_JSON_MAX_LINES or nodes_visited >= _EMBEDDED_JSON_MAX_NODES:
                return "\n".join(lines)

    return "\n".join(lines)


def _html_with_hydration(html: str) -> str:
    text = html_to_text(html)
    if len(text.strip()) < 400:
        extra = extract_embedded_json_text(html)
        if extra:
            text = f"{text}\n{extra}".strip() if text.strip() else extra
    return text


def needs_js_render(
    status: int,
    mime: str,
    html: str,
    text: str,
    headers: Mapping[str, str] | None = None,
) -> bool:
    if status != 200:
        return False
    if "html" not in (mime or "").lower():
        return False
    if detect_challenge(status, html, headers) is not None:
        return False
    if len((text or "").strip()) >= 250:
        return False
    low_html = (html or "").lower()
    if any(m in low_html for m in _SPA_MARKERS):
        return True
    return bool(_MODULE_SCRIPT_RE.search(html or ""))


@runtime_checkable
class JSRenderer(Protocol):
    async def render(self, url: str, timeout: float = 20.0) -> str | None: ...
    async def aclose(self) -> None: ...


class PlaywrightRenderer:
    """Optional lazy Playwright renderer; degrades cleanly if playwright is not installed."""

    def __init__(self, *, headless: bool = True, user_agent: str = UA):
        self._headless = headless
        self._user_agent = user_agent
        self._lock = asyncio.Lock()
        self._unavailable = False
        self._pw: Any = None
        self._browser: Any = None

    async def _ensure_browser(self) -> Any:
        if self._unavailable:
            return None
        if self._browser is not None:
            return self._browser
        async with self._lock:
            if self._unavailable:
                return None
            if self._browser is not None:
                return self._browser
            try:
                from playwright.async_api import async_playwright
            except ImportError:
                self._unavailable = True
                return None
            try:
                self._pw = await async_playwright().start()
                self._browser = await self._pw.chromium.launch(headless=self._headless)
            except Exception:
                self._unavailable = True
                return None
            return self._browser

    async def render(self, url: str, timeout: float = 20.0) -> str | None:
        browser = await self._ensure_browser()
        if browser is None:
            return None
        context = None
        try:
            context = await browser.new_context(user_agent=self._user_agent)
            page = await context.new_page()

            async def _route_handler(route: Any) -> None:
                if route.request.resource_type in ("image", "media", "font", "stylesheet"):
                    await route.abort()
                else:
                    await route.continue_()

            await page.route("**/*", _route_handler)
            await page.goto(url, wait_until="domcontentloaded", timeout=int(timeout * 1000))
            try:
                await page.wait_for_load_state("networkidle", timeout=min(5000, int(timeout * 1000)))
            except Exception:
                pass
            return await page.content()
        except Exception:
            return None
        finally:
            if context is not None:
                try:
                    await context.close()
                except Exception:
                    pass

    async def aclose(self) -> None:
        async with self._lock:
            browser, self._browser = self._browser, None
            pw, self._pw = self._pw, None
        if browser is not None:
            try:
                await browser.close()
            except Exception:
                pass
        if pw is not None:
            try:
                await pw.stop()
            except Exception:
                pass


class Fetcher:
    def __init__(
        self,
        cache_dir: Path,
        offline: bool = False,
        local_map: dict[str, Path] | None = None,
        per_domain: int = 3,
        timeout: float = 15.0,
        total_concurrency: int = 16,
        cache_ttl: float | None = DEFAULT_CACHE_TTL,
        *,
        http_backend: Literal["httpx", "curl_cffi", "auto"] = "httpx",
        js_renderer: JSRenderer | None = None,
        js_fallback: bool = False,
        js_concurrency: int = 2,
        js_timeout: float = 20.0,
        pdf_engine: PdfEngine = "pdfplumber",
        max_retries: int = 2,
        retry_base_delay: float = 0.5,
        max_retry_after: float = 5.0,
    ):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.blobs_dir = self.cache_dir / "blobs"
        self.meta_dir = self.cache_dir / "meta"
        self.blobs_dir.mkdir(parents=True, exist_ok=True)
        self.meta_dir.mkdir(parents=True, exist_ok=True)
        self.offline = offline
        self.cache_ttl = cache_ttl
        self.local_map = {normalize_url(k): Path(v) for k, v in (local_map or {}).items()}
        self.per_domain = per_domain
        self.timeout = timeout
        self.http_backend = http_backend
        self.active_http_backend: str | None = None
        self.js_renderer: JSRenderer | None = js_renderer
        self._owns_js_renderer = False
        self.js_fallback = js_fallback
        self.js_timeout = js_timeout
        self.pdf_engine: PdfEngine = pdf_engine
        self.max_retries = max(0, int(max_retries))
        self.retry_base_delay = max(0.0, float(retry_base_delay))
        self.max_retry_after = max(0.0, float(max_retry_after))
        self._sem: dict[str, asyncio.Semaphore] = {}
        self._global = asyncio.Semaphore(total_concurrency)
        self._js_sem = asyncio.Semaphore(max(1, int(js_concurrency)))
        self.stats = {
            "fetched": 0,
            "cache_hits": 0,
            "cache_expired": 0,
            "blob_dedup_hits": 0,
            "failed": 0,
            "blocked": 0,
            "retried": 0,
            "js_rendered": 0,
        }
        self._client: Any = None

    async def __aenter__(self):
        headers = {"User-Agent": UA, "Accept-Language": "en,uk;q=0.8,de;q=0.6"}
        self._client = None
        self.active_http_backend = None
        if self.http_backend in ("curl_cffi", "auto"):
            try:
                from curl_cffi.requests import AsyncSession

                session = AsyncSession(impersonate="chrome", headers=headers, timeout=self.timeout)
                self._client = session
                self.active_http_backend = "curl_cffi"
            except ImportError:
                self._client = None
        if self._client is None:
            self._client = httpx.AsyncClient(
                headers=headers,
                follow_redirects=True,
                timeout=self.timeout,
                http2=False,
                trust_env=True,
            )
            self.active_http_backend = "httpx"
        if self.js_renderer is None and self.js_fallback:
            self.js_renderer = PlaywrightRenderer()
            self._owns_js_renderer = True
        return self

    async def __aexit__(self, *exc):
        if self._client is not None:
            if hasattr(self._client, "aclose"):
                await self._client.aclose()
            elif hasattr(self._client, "close"):
                res = self._client.close()
                if asyncio.iscoroutine(res):
                    await res
            self._client = None
        if self._owns_js_renderer and self.js_renderer is not None:
            await self.js_renderer.aclose()
            self.js_renderer = None
            self._owns_js_renderer = False

    def _sem_for(self, netloc: str) -> asyncio.Semaphore:
        if netloc not in self._sem:
            self._sem[netloc] = asyncio.Semaphore(self.per_domain)
        return self._sem[netloc]

    def _url_key(self, url: str) -> str:
        return hashlib.sha256(url.encode("utf-8")).hexdigest()

    def _meta_path(self, url: str) -> Path:
        return self.meta_dir / f"{self._url_key(url)}.json"

    def _blob_path(self, digest: str) -> Path:
        if not _SHA256_RE.match(digest):
            raise ValueError(f"invalid sha256 digest: {digest!r}")
        return self.blobs_dir / digest

    def _legacy_cache_path(self, url: str) -> Path:
        return self.cache_dir / f"{self._url_key(url)}.json"

    def _is_expired(self, fetched_at: str | None, meta_ttl: float | None, fallback_mtime: float | None = None) -> bool:
        if self.offline or self.cache_ttl is None:
            return False
        if self.cache_ttl <= 0:
            return True
        ts: float | None = None
        if fetched_at:
            try:
                ts = datetime.fromisoformat(fetched_at.replace("Z", "+00:00")).timestamp()
            except ValueError:
                ts = None
        if ts is None:
            ts = fallback_mtime
        if ts is None:
            return True
        return (time.time() - ts) > self.cache_ttl

    def _write_cache(self, url: str, final_url: str, status: int, mime: str, data: bytes,
                     fetched_at: str | None = None) -> str:
        digest = hashlib.sha256(data).hexdigest()
        bp = self._blob_path(digest)
        if bp.exists():
            self.stats["blob_dedup_hits"] += 1
        else:
            _atomic_write_bytes(bp, data)
        meta = {
            "version": 2,
            "url": url,
            "final_url": final_url,
            "status": status,
            "mime": mime,
            "sha256": digest,
            "fetched_at": fetched_at or now_iso(),
            "ttl_sec": self.cache_ttl,
        }
        _atomic_write_text(self._meta_path(url), json.dumps(meta))
        return digest

    def _read_cache(self, url: str) -> tuple[dict, bytes] | None:
        mp = self._meta_path(url)
        if mp.exists():
            try:
                meta = json.loads(mp.read_text(encoding="utf-8"))
                if not isinstance(meta, dict):
                    return None
                required = ("final_url", "status", "mime", "sha256")
                if not all(k in meta for k in required):
                    return None
                sha = meta["sha256"]
                if not isinstance(sha, str) or not _SHA256_RE.match(sha):
                    return None
                mtime = mp.stat().st_mtime
                if self._is_expired(meta.get("fetched_at"), meta.get("ttl_sec"), fallback_mtime=mtime):
                    self.stats["cache_expired"] += 1
                    return None
                bp = self._blob_path(sha)
                if not bp.exists():
                    return None
                data = bp.read_bytes()
                if hashlib.sha256(data).hexdigest() != sha:
                    return None
                return meta, data
            except (OSError, json.JSONDecodeError, ValueError):
                return None

        lp = self._legacy_cache_path(url)
        if lp.exists():
            try:
                rec = json.loads(lp.read_text(encoding="utf-8"))
                if not isinstance(rec, dict) or not all(k in rec for k in ("final_url", "status", "mime", "data")):
                    return None
                data = bytes.fromhex(rec["data"])
                mtime = lp.stat().st_mtime
                fetched_at = datetime.fromtimestamp(mtime, tz=timezone.utc).isoformat()
                if self._is_expired(fetched_at, None, fallback_mtime=mtime):
                    self.stats["cache_expired"] += 1
                    return None
                digest = self._write_cache(url, rec["final_url"], rec["status"], rec["mime"], data, fetched_at=fetched_at)
                lp.unlink(missing_ok=True)
                meta = {
                    "version": 2,
                    "url": url,
                    "final_url": rec["final_url"],
                    "status": rec["status"],
                    "mime": rec["mime"],
                    "sha256": digest,
                    "fetched_at": fetched_at,
                    "ttl_sec": self.cache_ttl,
                }
                return meta, data
            except (OSError, json.JSONDecodeError, ValueError):
                return None
        return None

    def _build_page(
        self,
        url: str,
        final_url: str,
        status: int,
        mime: str,
        data: bytes,
        from_cache: bool,
        fetched_at: str | None = None,
        sha256: str | None = None,
        *,
        precomputed_text: str | None = None,
    ) -> Page:
        snapshot = "sha256:" + (sha256 or hashlib.sha256(data).hexdigest())
        low_mime = (mime or "").lower()
        if "pdf" in low_mime or data[:5] == b"%PDF-":
            text = precomputed_text if precomputed_text is not None else pdf_to_text(data, engine=self.pdf_engine)
            return Page(
                url=url,
                final_url=final_url,
                domain=domain_of(final_url),
                status=status,
                mime="application/pdf",
                text=text,
                html=None,
                raw_json=None,
                fetched_at=fetched_at or now_iso(),
                snapshot=snapshot,
                from_cache=from_cache,
            )

        is_json_mime = "json" in low_mime
        if is_json_mime or data.lstrip()[:1] in (b"{", b"["):
            raw_str = data.decode("utf-8", errors="replace")
            try:
                parsed = json.loads(raw_str.lstrip("\ufeff"))
                return Page(
                    url=url,
                    final_url=final_url,
                    domain=domain_of(final_url),
                    status=status,
                    mime="application/json",
                    text=render_json_page(parsed),
                    html=None,
                    raw_json=raw_str,
                    fetched_at=fetched_at or now_iso(),
                    snapshot=snapshot,
                    from_cache=from_cache,
                )
            except (json.JSONDecodeError, TypeError, ValueError):
                if is_json_mime:
                    return Page(
                        url=url,
                        final_url=final_url,
                        domain=domain_of(final_url),
                        status=status,
                        mime="application/json",
                        text="",
                        html=None,
                        raw_json=raw_str,
                        fetched_at=fetched_at or now_iso(),
                        snapshot=snapshot,
                        from_cache=from_cache,
                    )

        html = data.decode("utf-8", errors="replace")
        text = precomputed_text if precomputed_text is not None else _html_with_hydration(html)
        return Page(
            url=url,
            final_url=final_url,
            domain=domain_of(final_url),
            status=status,
            mime=mime,
            text=text,
            html=html,
            raw_json=None,
            fetched_at=fetched_at or now_iso(),
            snapshot=snapshot,
            from_cache=from_cache,
        )

    async def _build_page_async(
        self,
        url: str,
        final_url: str,
        status: int,
        mime: str,
        data: bytes,
        from_cache: bool,
        fetched_at: str | None = None,
        sha256: str | None = None,
    ) -> Page:
        low_mime = (mime or "").lower()
        precomputed_text: str | None = None
        if "pdf" in low_mime or data[:5] == b"%PDF-":
            precomputed_text = await extract_pdf_text_async(data, engine=self.pdf_engine)
        return self._build_page(
            url,
            final_url,
            status,
            mime,
            data,
            from_cache,
            fetched_at=fetched_at,
            sha256=sha256,
            precomputed_text=precomputed_text,
        )

    async def _http_get(self, url: str) -> Any:
        if self.active_http_backend == "curl_cffi":
            return await self._client.get(url, allow_redirects=True)
        return await self._client.get(url)

    async def fetch_bytes(
        self,
        url: str,
        *,
        max_bytes: int = 5 * 1024 * 1024,
        allowed_mime_prefix: str | None = None,
    ) -> bytes | None:
        """Fetch raw bytes (e.g. product images for barcode recovery) with size & MIME guards."""
        url = normalize_url(url)
        if urlsplit(url).scheme not in ("http", "https"):
            return None
        prefix = allowed_mime_prefix.lower() if allowed_mime_prefix else None

        if url in self.local_map:
            path = self.local_map[url]
            try:
                data = path.read_bytes()
            except OSError:
                return None
            if len(data) > max_bytes:
                return None
            self.stats["cache_hits"] += 1
            return data

        cached = self._read_cache(url)
        if cached is not None:
            meta, data = cached
            if prefix is not None and not str(meta.get("mime", "")).lower().startswith(prefix):
                return None
            if len(data) > max_bytes:
                return None
            self.stats["cache_hits"] += 1
            return data

        if self.offline or (self._client is None and getattr(self, "_curl_session", None) is None):
            return None

        netloc = _netloc_of(url)
        try:
            async with self._global, self._sem_for(netloc):
                r = await self._http_get(url)
        except Exception:
            self.stats["failed"] += 1
            return None

        status = int(r.status_code)
        if status != 200:
            self.stats["failed"] += 1
            return None

        mime = r.headers.get("content-type", "").split(";")[0].strip().lower()
        if prefix is not None and not mime.startswith(prefix):
            return None

        content: bytes = r.content
        if len(content) > max_bytes:
            return None

        final_url = str(r.url)
        self.stats["fetched"] += 1
        self._write_cache(url, final_url, status, mime, content, fetched_at=now_iso())
        return content

    async def fetch(
        self,
        url: str,
        *,
        bypass_cache: bool = False,
        on_rejected: Callable[[str, str, str, int], None] | None = None,
    ) -> Page | None:
        url = normalize_url(url)
        if url in self.local_map:
            path = self.local_map[url]
            data = path.read_bytes()
            suf = path.suffix.lower()
            if suf == ".pdf":
                mime = "application/pdf"
            elif suf == ".json":
                mime = "application/json"
            else:
                mime = "text/html"
            self.stats["cache_hits"] += 1
            return await self._build_page_async(url, url, 200, mime, data, True)

        if not bypass_cache:
            cached = self._read_cache(url)
            if cached is not None:
                meta, data = cached
                self.stats["cache_hits"] += 1
                return await self._build_page_async(
                    url,
                    meta["final_url"],
                    meta["status"],
                    meta["mime"],
                    data,
                    True,
                    fetched_at=meta.get("fetched_at"),
                    sha256=meta.get("sha256"),
                )

        if self.offline or self._client is None:
            return None

        r = None
        last_exc: Exception | None = None
        netloc = _netloc_of(url)
        for attempt in range(self.max_retries + 1):
            retry_delay: float | None = None
            try:
                async with self._global, self._sem_for(netloc):
                    r = await self._http_get(url)
            except Exception as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    retry_delay = min(self.max_retry_after, self.retry_base_delay * (2 ** attempt))
                else:
                    self.stats["failed"] += 1
                    if on_rejected is not None:
                        on_rejected(url, "fetch_failed", str(exc)[:200], 0)
                    return None
            else:
                status = int(r.status_code)
                if status in _RETRYABLE_STATUSES and attempt < self.max_retries:
                    ra = _parse_retry_after(r.headers.get("retry-after"), self.max_retry_after)
                    retry_delay = ra if ra is not None else min(self.max_retry_after, self.retry_base_delay * (2 ** attempt))
                else:
                    break

            self.stats["retried"] += 1
            if retry_delay and retry_delay > 0:
                await asyncio.sleep(retry_delay)

        if r is None:
            self.stats["failed"] += 1
            if on_rejected is not None:
                on_rejected(url, "fetch_failed", str(last_exc)[:200] if last_exc else "no_response", 0)
            return None

        status = int(r.status_code)
        headers = r.headers
        mime = headers.get("content-type", "text/html").split(";")[0].strip().lower()
        content: bytes = r.content
        final_url = str(r.url)

        if "html" in mime:
            html_probe = content.decode("utf-8", errors="replace")
            challenge = detect_challenge(status, html_probe, headers)
            if challenge is not None:
                self.stats["blocked"] += 1
                if on_rejected is not None:
                    on_rejected(url, "challenge", challenge, status)
                return None
        elif status in (403, 451):
            challenge = detect_challenge(status, "", headers) or f"http_{status}"
            self.stats["blocked"] += 1
            if on_rejected is not None:
                on_rejected(url, "challenge", challenge, status)
            return None
        else:
            challenge = detect_challenge(status, "", headers)
            if challenge is not None:
                self.stats["blocked"] += 1
                if on_rejected is not None:
                    on_rejected(url, "challenge", challenge, status)
                return None

        if status >= 400:
            self.stats["failed"] += 1
            if on_rejected is not None:
                on_rejected(url, "fetch_failed", f"http_{status}", status)
            return None

        precomputed_text: str | None = None
        if status == 200 and "html" in mime:
            html_str = content.decode("utf-8", errors="replace")
            hydrated_text = _html_with_hydration(html_str)
            if needs_js_render(status, mime, html_str, hydrated_text, headers) and (self.js_renderer is not None or self.js_fallback):
                renderer = self.js_renderer
                if renderer is None:
                    renderer = PlaywrightRenderer()
                    self.js_renderer = renderer
                    self._owns_js_renderer = True
                async with self._js_sem:
                    rendered = await renderer.render(final_url, timeout=self.js_timeout)
                if rendered is not None:
                    rendered_challenge = detect_challenge(200, rendered)
                    if rendered_challenge is not None:
                        self.stats["blocked"] += 1
                        if on_rejected is not None:
                            on_rejected(url, "challenge", rendered_challenge, 200)
                        return None
                    rendered_text = _html_with_hydration(rendered)
                    if len(rendered_text.strip()) > len(hydrated_text.strip()):
                        content = rendered.encode("utf-8")
                        precomputed_text = rendered_text
                        self.stats["js_rendered"] += 1
                    else:
                        precomputed_text = hydrated_text
                else:
                    precomputed_text = hydrated_text
            else:
                precomputed_text = hydrated_text

        self.stats["fetched"] += 1
        fetched_at = now_iso()
        digest = self._write_cache(url, final_url, status, mime, content, fetched_at=fetched_at)
        if precomputed_text is None and ("pdf" in mime or content[:5] == b"%PDF-"):
            precomputed_text = await extract_pdf_text_async(content, engine=self.pdf_engine)
        return self._build_page(
            url,
            final_url,
            status,
            mime,
            content,
            False,
            fetched_at=fetched_at,
            sha256=digest,
            precomputed_text=precomputed_text,
        )

    async def fetch_many(
        self,
        urls: list[str],
        *,
        bypass_cache: bool = False,
        on_rejected: Callable[[str, str, str, int], None] | None = None,
    ) -> list[Page]:
        seen, uniq = set(), []
        for u in urls:
            n = normalize_url(u)
            if n not in seen:
                seen.add(n)
                uniq.append(n)
        pages = await asyncio.gather(*(self.fetch(u, bypass_cache=bypass_cache, on_rejected=on_rejected) for u in uniq))
        return [p for p in pages if p is not None and p.text.strip()]
