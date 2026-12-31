from __future__ import annotations

import asyncio
import random
import re
import time
from collections.abc import Awaitable, Callable, Iterable, Mapping
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Protocol, runtime_checkable
from urllib.parse import urlsplit, urlunsplit

import httpx

from ..models import Identifiers, Lead, QueryVariant, Tier

RETRYABLE_HTTP_STATUSES: frozenset[int] = frozenset({429, 502, 503, 504})
TIER_RANK: dict[Tier | None, int] = {"A": 5, "B": 4, "C": 3, "D": 2, "E": 1, None: 0}
_TRACKING = {"utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content", "fbclid", "gclid", "ref", "tag"}
_SITE_OP_RE = re.compile(r"(?:^|\s)site:(\S+)", re.I)


def _normalize_url(url: str) -> str:
    p = urlsplit(url.strip())
    q = "&".join(kv for kv in p.query.split("&") if kv and kv.split("=")[0] not in _TRACKING)
    return urlunsplit((p.scheme.lower(), p.netloc.lower(), p.path or "/", q, ""))


class ConnectorError(Exception):
    """Base error for source connectors."""


class RetryableConnectorError(ConnectorError):
    def __init__(self, message: str, *, status_code: int | None = None, retry_after: float | None = None):
        super().__init__(message)
        self.status_code = status_code
        self.retry_after = retry_after


class NonRetryableConnectorError(ConnectorError):
    def __init__(self, message: str, *, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


def parse_retry_after(header_val: str | None, max_wait: float = 30.0) -> float | None:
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


def check_response(r: httpx.Response, *, extra_retry_statuses: Iterable[int] = ()) -> None:
    status = r.status_code
    if 200 <= status < 300:
        return
    retry_statuses = RETRYABLE_HTTP_STATUSES | frozenset(extra_retry_statuses)
    retry_after = parse_retry_after(r.headers.get("retry-after"))
    snippet = ""
    try:
        snippet = r.text[:200].strip()
    except Exception:
        pass
    msg = f"HTTP {status}" + (f": {snippet}" if snippet else "")
    if status in retry_statuses:
        raise RetryableConnectorError(msg, status_code=status, retry_after=retry_after)
    raise NonRetryableConnectorError(msg, status_code=status)


@asynccontextmanager
async def http_client_scope(
    injected: httpx.AsyncClient | None,
    *,
    timeout: float = 12.0,
    headers: Mapping[str, str] | None = None,
    follow_redirects: bool = True,
):
    if injected is not None:
        yield injected
        return
    async with httpx.AsyncClient(
        timeout=timeout,
        trust_env=True,
        follow_redirects=follow_redirects,
        headers=dict(headers) if headers else None,
    ) as client:
        yield client


def split_site_operator(text: str) -> tuple[str | None, str]:
    m = _SITE_OP_RE.search(text)
    if not m:
        return None, text.strip()
    domain = m.group(1).strip().strip(".,;").lower()
    if domain.startswith("www."):
        domain = domain[4:]
    cleaned = _SITE_OP_RE.sub(" ", text, count=1)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return (domain or None), cleaned


def _is_url_like(s: str) -> bool:
    st = s.strip().lower()
    return st.startswith(("http://", "https://"))


def dedup_leads(leads: Iterable[Lead]) -> list[Lead]:
    best: dict[str, Lead] = {}
    order: list[str] = []
    for lead in leads:
        key = _normalize_url(lead.url)
        if key not in best:
            best[key] = lead
            order.append(key)
            continue
        cur = best[key]
        cur_score = (
            TIER_RANK.get(cur.tier_hint, 0),
            0 if _is_url_like(cur.title) else 1,
            len(cur.title.strip()),
            len(cur.snippet.strip()),
        )
        new_score = (
            TIER_RANK.get(lead.tier_hint, 0),
            0 if _is_url_like(lead.title) else 1,
            len(lead.title.strip()),
            len(lead.snippet.strip()),
        )
        if new_score > cur_score:
            best[key] = lead
    return [best[k] for k in order]


class RateLimiter:
    def __init__(
        self,
        max_concurrency: int = 4,
        min_interval_sec: float = 0.0,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ):
        self.max_concurrency = max(1, int(max_concurrency))
        self.min_interval_sec = max(0.0, float(min_interval_sec))
        self._clock = clock
        self._sleep = sleep
        self._sem: asyncio.Semaphore | None = None
        self._pace_lock: asyncio.Lock | None = None
        self._next_allowed: float = 0.0

    def _ensure_primitives(self) -> tuple[asyncio.Semaphore, asyncio.Lock]:
        if self._sem is None:
            self._sem = asyncio.Semaphore(self.max_concurrency)
        if self._pace_lock is None:
            self._pace_lock = asyncio.Lock()
        return self._sem, self._pace_lock

    def penalize(self, delay_sec: float) -> None:
        if delay_sec <= 0:
            return
        target = self._clock() + float(delay_sec)
        if target > self._next_allowed:
            self._next_allowed = target

    @asynccontextmanager
    async def acquire(self):
        sem, pace_lock = self._ensure_primitives()
        await sem.acquire()
        try:
            async with pace_lock:
                now = self._clock()
                wait = max(0.0, self._next_allowed - now)
                scheduled = max(now, self._next_allowed)
                self._next_allowed = scheduled + self.min_interval_sec
            if wait > 0:
                await self._sleep(wait)
            yield
        finally:
            sem.release()


@runtime_checkable
class SourceConnector(Protocol):
    id: str
    tier: Tier
    capabilities: set[str]

    async def search(self, q: QueryVariant) -> list[Lead]: ...
    async def lookup(self, ids: Identifiers) -> list[Lead]: ...


class CircuitBreaker:
    def __init__(
        self,
        failures: int = 3,
        cooldown: float = 60.0,
        *,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.failures = failures
        self.cooldown = cooldown
        self._clock = clock
        self.count = 0
        self.open_until = 0.0
        self.last_error: str | None = None
        self.total_failures = 0

    def ok(self) -> bool:
        return self._clock() >= self.open_until

    def success(self) -> None:
        self.count = 0
        self.last_error = None

    def trip(self, reason: str = "") -> None:
        self.open_until = self._clock() + self.cooldown
        self.last_error = reason

    def failure(self, error: str | None = None) -> None:
        self.count += 1
        self.total_failures += 1
        if error is not None:
            self.last_error = error
        if self.count >= self.failures:
            self.open_until = self._clock() + self.cooldown
            self.count = 0


def _is_retryable_exception(exc: BaseException) -> bool:
    if isinstance(exc, RetryableConnectorError):
        return True
    if isinstance(exc, NonRetryableConnectorError):
        return False
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError, httpx.TimeoutException, httpx.TransportError)):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in RETRYABLE_HTTP_STATUSES
    return False


class ConnectorRegistry:
    """Runs search/lookup/find_similar across connectors with rate limiting, retries, and circuit breakers."""

    def __init__(
        self,
        connectors: list[SourceConnector],
        timeout: float = 12.0,
        *,
        fallback_connectors: list[SourceConnector] | None = None,
        max_retries: int = 2,
        base_backoff_sec: float = 0.5,
        max_backoff_sec: float = 8.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        jitter: Callable[[float, float], float] = random.uniform,
    ):
        self.connectors: list[SourceConnector] = list(connectors)
        self.fallback_connectors: list[SourceConnector] = list(fallback_connectors or [])
        self.timeout = timeout
        self.max_retries = max(0, int(max_retries))
        self.base_backoff_sec = max(0.0, float(base_backoff_sec))
        self.max_backoff_sec = max(self.base_backoff_sec, float(max_backoff_sec))
        self._clock = clock
        self._sleep = sleep
        self._jitter = jitter
        self.breakers: dict[str, CircuitBreaker] = {}
        self.limiters: dict[str, RateLimiter] = {}
        self.failed: set[str] = set()
        self.errors: dict[str, str] = {}
        self.calls = 0

        for c in self.connectors + self.fallback_connectors:
            self._init_connector_state(c)

    def _init_connector_state(self, c: SourceConnector) -> None:
        if c.id not in self.breakers:
            self.breakers[c.id] = CircuitBreaker(clock=self._clock)
        if c.id not in self.limiters:
            existing = getattr(c, "limiter", None)
            if isinstance(existing, RateLimiter):
                self.limiters[c.id] = existing
            else:
                max_conc = int(getattr(c, "max_concurrency", 4))
                min_int = float(getattr(c, "min_interval_sec", 0.0))
                self.limiters[c.id] = RateLimiter(
                    max_concurrency=max_conc,
                    min_interval_sec=min_int,
                    clock=self._clock,
                    sleep=self._sleep,
                )

    def register(self, c: SourceConnector) -> None:
        self.connectors.append(c)
        self._init_connector_state(c)

    def _backoff_delay(self, attempt: int, retry_after: float | None = None) -> float:
        if retry_after is not None:
            return min(max(0.0, retry_after), self.max_backoff_sec)
        exp = min(self.max_backoff_sec, self.base_backoff_sec * (2 ** attempt))
        if exp <= 0:
            return 0.0
        return float(self._jitter(0.0, exp))

    async def _run_factory(self, c: SourceConnector, coro_factory: Callable[[], Awaitable[list[Lead]]]) -> list[Lead]:
        self._init_connector_state(c)
        br = self.breakers[c.id]
        limiter = self.limiters[c.id]
        if not br.ok():
            return []

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            if not br.ok():
                return []
            self.calls += 1
            retry_delay: float | None = None
            try:
                if not br.ok():
                    return []
                async with limiter.acquire():
                    if not br.ok():
                        return []
                    res = await asyncio.wait_for(coro_factory(), self.timeout)
                br.success()
                return res
            except Exception as exc:
                last_exc = exc
                err_msg = f"{type(exc).__name__}: {exc}"
                if isinstance(exc, NonRetryableConnectorError) and (
                    exc.status_code in (202, 401, 403, 451) or "challenge" in err_msg.lower()
                ):
                    br.trip(err_msg)
                retryable = _is_retryable_exception(exc)
                if retryable and isinstance(exc, RetryableConnectorError) and exc.retry_after is not None:
                    limiter.penalize(exc.retry_after)
                    retry_delay = self._backoff_delay(attempt, exc.retry_after)
                elif retryable:
                    retry_delay = self._backoff_delay(attempt, None)
                if not retryable or attempt >= self.max_retries:
                    br.failure(err_msg)
                    self.failed.add(c.id)
                    self.errors[c.id] = err_msg
                    return []
            if retry_delay is not None and retry_delay > 0:
                await self._sleep(retry_delay)

        if last_exc is not None:
            err_msg = f"{type(last_exc).__name__}: {last_exc}"
            br.failure(err_msg)
            self.failed.add(c.id)
            self.errors[c.id] = err_msg
        return []

    async def _run(self, c: SourceConnector, coro: Awaitable[list[Lead]]) -> list[Lead]:
        return await self._run_factory(c, lambda: coro)

    def _dedup_queries(self, queries: list[QueryVariant]) -> list[QueryVariant]:
        seen: set[str] = set()
        out: list[QueryVariant] = []
        for q in queries:
            key = q.text.strip().lower()
            if not key or key in seen:
                continue
            seen.add(key)
            out.append(q)
        return out

    async def search_all(self, queries: list[QueryVariant]) -> list[Lead]:
        unique_queries = self._dedup_queries(queries)
        if not unique_queries:
            return []
        search_connectors = [c for c in self.connectors if "search" in c.capabilities]
        if not search_connectors:
            return []
        failed_before = set(self.failed)
        open_breaker_seen = any(not self.breakers[c.id].ok() for c in search_connectors)

        tasks = [
            self._run_factory(c, lambda c=c, q=q: c.search(q))
            for q in unique_queries
            for c in search_connectors
        ]
        results = await asyncio.gather(*tasks)
        leads = dedup_leads(l for group in results for l in group)

        primary_had_failure = (
            open_breaker_seen
            or bool(self.failed - failed_before)
            or any(c.id in self.failed for c in search_connectors)
        )
        if not leads and primary_had_failure and self.fallback_connectors:
            fb_connectors = [c for c in self.fallback_connectors if "search" in c.capabilities]
            if fb_connectors:
                fb_tasks = [
                    self._run_factory(c, lambda c=c, q=q: c.search(q))
                    for q in unique_queries
                    for c in fb_connectors
                ]
                fb_results = await asyncio.gather(*fb_tasks)
                leads = dedup_leads(l for group in fb_results for l in group)
        return leads

    async def lookup_all(self, ids: Identifiers) -> list[Lead]:
        if not ids.any():
            return []
        lookup_connectors = [c for c in self.connectors if "lookup_by_id" in c.capabilities]
        tasks = [
            self._run_factory(c, lambda c=c: c.lookup(ids))
            for c in lookup_connectors
        ]
        results = await asyncio.gather(*tasks)
        return dedup_leads(l for group in results for l in group)

    async def find_similar_all(self, url: str, num_results: int = 5) -> list[Lead]:
        sim_connectors = [c for c in self.connectors if "find_similar" in c.capabilities and hasattr(c, "find_similar")]
        if not sim_connectors:
            return []
        tasks = [
            self._run_factory(c, lambda c=c: c.find_similar(url, num_results=num_results))
            for c in sim_connectors
        ]
        results = await asyncio.gather(*tasks)
        return dedup_leads(l for group in results for l in group)
