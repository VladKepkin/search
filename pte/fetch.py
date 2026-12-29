"""Fetcher: httpx with content-addressed disk cache, per-domain concurrency, offline mode, PDF/HTML text extraction."""
from __future__ import annotations

import asyncio
import hashlib
import io
import json
import os
import re
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import httpx
from selectolax.parser import HTMLParser

from .models import Page, now_iso

UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36 PTE/0.1"
TRACKING = {"utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content", "fbclid", "gclid", "ref", "tag"}
DEFAULT_CACHE_TTL: float | None = 7 * 86400
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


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


def domain_of(url: str) -> str:
    host = urlsplit(url).netloc.lower()
    return host[4:] if host.startswith("www.") else host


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


def pdf_to_text(data: bytes) -> str:
    import pdfplumber
    parts = []
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        for page in pdf.pages[:40]:
            parts.append(page.extract_text() or "")
    return "\n".join(parts)


class Fetcher:
    def __init__(self, cache_dir: Path, offline: bool = False, local_map: dict[str, Path] | None = None,
                 per_domain: int = 3, timeout: float = 15.0, total_concurrency: int = 16,
                 cache_ttl: float | None = DEFAULT_CACHE_TTL):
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
        self._sem: dict[str, asyncio.Semaphore] = {}
        self._global = asyncio.Semaphore(total_concurrency)
        self.stats = {"fetched": 0, "cache_hits": 0, "cache_expired": 0, "blob_dedup_hits": 0, "failed": 0}
        self._client: httpx.AsyncClient | None = None

    async def __aenter__(self):
        self._client = httpx.AsyncClient(headers={"User-Agent": UA, "Accept-Language": "en,uk;q=0.8,de;q=0.6"},
                                         follow_redirects=True, timeout=self.timeout, http2=False, trust_env=True)
        return self

    async def __aexit__(self, *exc):
        if self._client:
            await self._client.aclose()

    def _sem_for(self, domain: str) -> asyncio.Semaphore:
        if domain not in self._sem:
            self._sem[domain] = asyncio.Semaphore(self.per_domain)
        return self._sem[domain]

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

    def _build_page(self, url: str, final_url: str, status: int, mime: str, data: bytes, from_cache: bool,
                    fetched_at: str | None = None, sha256: str | None = None) -> Page:
        snapshot = "sha256:" + (sha256 or hashlib.sha256(data).hexdigest())
        if "pdf" in mime or data[:5] == b"%PDF-":
            text, html, mime = pdf_to_text(data), None, "application/pdf"
        else:
            html = data.decode("utf-8", errors="replace")
            text = html_to_text(html)
        return Page(url=url, final_url=final_url, domain=domain_of(final_url), status=status, mime=mime, text=text,
                    html=html, fetched_at=fetched_at or now_iso(), snapshot=snapshot, from_cache=from_cache)

    async def fetch(self, url: str) -> Page | None:
        url = normalize_url(url)
        if url in self.local_map:
            data = self.local_map[url].read_bytes()
            mime = "application/pdf" if self.local_map[url].suffix.lower() == ".pdf" else "text/html"
            self.stats["cache_hits"] += 1
            return self._build_page(url, url, 200, mime, data, True)
        cached = self._read_cache(url)
        if cached is not None:
            meta, data = cached
            self.stats["cache_hits"] += 1
            return self._build_page(url, meta["final_url"], meta["status"], meta["mime"], data, True,
                                    fetched_at=meta.get("fetched_at"), sha256=meta.get("sha256"))
        if self.offline or self._client is None:
            return None
        async with self._global, self._sem_for(domain_of(url)):
            try:
                r = await self._client.get(url)
            except Exception:
                self.stats["failed"] += 1
                return None
        if r.status_code >= 400:
            self.stats["failed"] += 1
            return None
        self.stats["fetched"] += 1
        mime = r.headers.get("content-type", "text/html").split(";")[0].strip().lower()
        fetched_at = now_iso()
        digest = self._write_cache(url, str(r.url), r.status_code, mime, r.content, fetched_at=fetched_at)
        return self._build_page(url, str(r.url), r.status_code, mime, r.content, False,
                                fetched_at=fetched_at, sha256=digest)

    async def fetch_many(self, urls: list[str]) -> list[Page]:
        seen, uniq = set(), []
        for u in urls:
            n = normalize_url(u)
            if n not in seen:
                seen.add(n)
                uniq.append(n)
        pages = await asyncio.gather(*(self.fetch(u) for u in uniq))
        return [p for p in pages if p is not None and p.text.strip()]
