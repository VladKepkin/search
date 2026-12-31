"""PostgreSQL storage backend for Product Truth Engine (psycopg v3)."""
from __future__ import annotations

import json
import queue
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

from .base import (
    ALIAS_TYPES,
    ExtraKeyStat,
    ProductRecord,
    RunRecord,
    normalize_query_alias,
    variant_axes_compatible,
)

_MAX_SAMPLE_VALUES = 5


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _merge_sample_values(existing: list[Any], new_value: Any) -> list[Any]:
    if new_value is None:
        return existing[:_MAX_SAMPLE_VALUES]
    serialized_new = json.dumps(new_value, sort_keys=True, ensure_ascii=False, default=str)
    for item in existing:
        if json.dumps(item, sort_keys=True, ensure_ascii=False, default=str) == serialized_new:
            return existing[:_MAX_SAMPLE_VALUES]
    if len(existing) >= _MAX_SAMPLE_VALUES:
        return existing[:_MAX_SAMPLE_VALUES]
    return [*existing, new_value]


def _tuple_to_product(row: tuple[Any, ...]) -> ProductRecord:
    return ProductRecord(
        product_id=row[0],
        canonical_key=row[1],
        canonical_name=row[2],
        brand=row[3],
        model=row[4],
        model_normalized=row[5],
        category=row[6],
        gtins=tuple(json.loads(row[7] or "[]")),
        mpn=row[8],
        variant_axes=dict(json.loads(row[9] or "{}")),
        created_at=row[10],
        updated_at=row[11],
    )


def _tuple_to_run(row: tuple[Any, ...]) -> RunRecord:
    return RunRecord(
        run_id=row[0],
        product_id=row[1],
        query=row[2],
        mode=row[3],
        duration_ms=int(row[4]),
        cost_usd=float(row[5]),
        verified_count=int(row[6]),
        conflict_count=int(row[7]),
        unknown_count=int(row[8]),
        doc_json=row[9],
        trace_json=row[10],
        created_at=row[11],
    )


_PRODUCT_COLS = (
    "product_id, canonical_key, canonical_name, brand, model, "
    "model_normalized, category, gtins_json, mpn, variant_axes_json, "
    "created_at, updated_at"
)
_RUN_COLS = (
    "run_id, product_id, query, mode, duration_ms, cost_usd, "
    "verified_count, conflict_count, unknown_count, doc_json, trace_json, created_at"
)

_SCHEMA_STATEMENTS = (
    """
    CREATE TABLE IF NOT EXISTS products (
        product_id TEXT PRIMARY KEY,
        canonical_key TEXT,
        canonical_name TEXT NOT NULL DEFAULT '',
        brand TEXT,
        model TEXT,
        model_normalized TEXT,
        category TEXT NOT NULL DEFAULT 'other',
        gtins_json TEXT NOT NULL DEFAULT '[]',
        mpn TEXT,
        variant_axes_json TEXT NOT NULL DEFAULT '{}',
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_products_canonical_key ON products(canonical_key)",
    """
    CREATE TABLE IF NOT EXISTS product_aliases (
        alias_key TEXT NOT NULL,
        alias_type TEXT NOT NULL CHECK (alias_type IN ('gtin', 'mpn', 'canonical', 'query')),
        product_id TEXT NOT NULL REFERENCES products(product_id) ON DELETE CASCADE,
        created_at TEXT NOT NULL,
        UNIQUE(alias_key, alias_type)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_product_aliases_product_id ON product_aliases(product_id)",
    """
    CREATE TABLE IF NOT EXISTS runs (
        run_id TEXT PRIMARY KEY,
        product_id TEXT REFERENCES products(product_id) ON DELETE SET NULL,
        query TEXT NOT NULL DEFAULT '',
        mode TEXT NOT NULL DEFAULT 'balanced',
        duration_ms INTEGER NOT NULL DEFAULT 0,
        cost_usd DOUBLE PRECISION NOT NULL DEFAULT 0.0,
        verified_count INTEGER NOT NULL DEFAULT 0,
        conflict_count INTEGER NOT NULL DEFAULT 0,
        unknown_count INTEGER NOT NULL DEFAULT 0,
        doc_json TEXT NOT NULL DEFAULT '{}',
        trace_json TEXT NOT NULL DEFAULT '{}',
        created_at TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_runs_product_id ON runs(product_id)",
    "CREATE INDEX IF NOT EXISTS idx_runs_created_at ON runs(created_at DESC)",
    """
    CREATE TABLE IF NOT EXISTS ledger_reliability (
        domain TEXT NOT NULL,
        category TEXT NOT NULL,
        field TEXT NOT NULL,
        alpha DOUBLE PRECISION NOT NULL DEFAULT 1.0,
        beta DOUBLE PRECISION NOT NULL DEFAULT 1.0,
        updated_at TEXT NOT NULL,
        PRIMARY KEY (domain, category, field)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS query_template_stats (
        template_id TEXT NOT NULL,
        category TEXT NOT NULL,
        hits INTEGER NOT NULL DEFAULT 0,
        attempts INTEGER NOT NULL DEFAULT 0,
        updated_at TEXT NOT NULL,
        PRIMARY KEY (template_id, category)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS extra_key_stats (
        category TEXT NOT NULL,
        normalized_key TEXT NOT NULL,
        raw_key TEXT NOT NULL,
        seen_count INTEGER NOT NULL DEFAULT 0,
        sample_values_json TEXT NOT NULL DEFAULT '[]',
        last_seen_at TEXT NOT NULL,
        PRIMARY KEY (category, normalized_key)
    )
    """,
)


class PostgresStorage:
    """Thread-safe PostgreSQL implementation of :class:`PTEStorage`."""

    def __init__(
        self,
        dsn: str,
        *,
        max_pool_size: int = 8,
        connect_fn: Callable[[str], Any] | None = None,
    ) -> None:
        self.dsn = dsn
        self._max_pool_size = max(1, int(max_pool_size))
        self._pool: queue.LifoQueue[Any] = queue.LifoQueue(maxsize=self._max_pool_size)
        if connect_fn is not None:
            self._connect_fn = connect_fn
        else:
            try:
                import psycopg  # type: ignore[import-not-found]
            except ImportError as exc:
                raise RuntimeError(
                    "PostgresStorage requires 'psycopg' (v3). "
                    "Install with: pip install 'psycopg[binary]>=3.1'"
                ) from exc
            self._connect_fn = psycopg.connect
        self.init_schema()

    @contextmanager
    def _connection(self) -> Iterator[Any]:
        try:
            conn = self._pool.get_nowait()
        except queue.Empty:
            conn = self._connect_fn(self.dsn)
        failed = False
        try:
            yield conn
            conn.commit()
        except Exception:
            failed = True
            try:
                conn.rollback()
            except Exception:
                pass
            raise
        finally:
            if failed:
                try:
                    conn.close()
                except Exception:
                    pass
            else:
                try:
                    self._pool.put_nowait(conn)
                except queue.Full:
                    try:
                        conn.close()
                    except Exception:
                        pass

    def init_schema(self) -> None:
        with self._connection() as conn:
            cur = conn.cursor()
            try:
                for stmt in _SCHEMA_STATEMENTS:
                    cur.execute(stmt)
            finally:
                cur.close()

    def close(self) -> None:
        while True:
            try:
                conn = self._pool.get_nowait()
            except queue.Empty:
                break
            try:
                conn.close()
            except Exception:
                pass

    def _find_by_alias(
        self,
        cur: Any,
        alias_type: str,
        alias_key: str,
        required_variant_axes: Mapping[str, str] | None,
    ) -> ProductRecord | None:
        cur.execute(
            f"""
            SELECT p.{_PRODUCT_COLS.replace(', ', ', p.')}
            FROM products p
            JOIN product_aliases a ON a.product_id = p.product_id
            WHERE a.alias_type = %s AND a.alias_key = %s
            LIMIT 1
            """,
            (alias_type, alias_key),
        )
        row = cur.fetchone()
        if row is None:
            return None
        rec = _tuple_to_product(row)
        if not variant_axes_compatible(rec.variant_axes, required_variant_axes):
            return None
        return rec

    def find_product(
        self,
        *,
        gtins: Sequence[str] = (),
        mpn: str | None = None,
        query: str | None = None,
        canonical_key: str | None = None,
        required_variant_axes: Mapping[str, str] | None = None,
    ) -> ProductRecord | None:
        with self._connection() as conn:
            cur = conn.cursor()
            try:
                for g in gtins:
                    gk = (g or "").strip()
                    if not gk:
                        continue
                    rec = self._find_by_alias(cur, "gtin", gk, required_variant_axes)
                    if rec is not None:
                        return rec

                if mpn and mpn.strip():
                    mk = mpn.strip().lower()
                    rec = self._find_by_alias(cur, "mpn", mk, required_variant_axes)
                    if rec is None:
                        rec = self._find_by_alias(cur, "mpn", mpn.strip(), required_variant_axes)
                    if rec is not None:
                        return rec

                if canonical_key and canonical_key.strip():
                    ck = canonical_key.strip()
                    rec = self._find_by_alias(cur, "canonical", ck, required_variant_axes)
                    if rec is not None:
                        return rec
                    cur.execute(
                        f"SELECT {_PRODUCT_COLS} FROM products WHERE canonical_key = %s LIMIT 1",
                        (ck,),
                    )
                    row = cur.fetchone()
                    if row is not None:
                        cand = _tuple_to_product(row)
                        if variant_axes_compatible(cand.variant_axes, required_variant_axes):
                            return cand

                if query and query.strip():
                    qk = normalize_query_alias(query)
                    rec = self._find_by_alias(cur, "query", qk, required_variant_axes)
                    if rec is not None:
                        return rec

                return None
            finally:
                cur.close()

    def get_product(self, product_id: str) -> ProductRecord | None:
        with self._connection() as conn:
            cur = conn.cursor()
            try:
                cur.execute(
                    f"SELECT {_PRODUCT_COLS} FROM products WHERE product_id = %s",
                    (product_id,),
                )
                row = cur.fetchone()
                return _tuple_to_product(row) if row is not None else None
            finally:
                cur.close()

    def upsert_product(
        self,
        product: ProductRecord,
        aliases: Sequence[tuple[str, str]],
    ) -> ProductRecord:
        now = _now_iso()
        created_at = product.created_at or now
        updated_at = product.updated_at or now
        with self._connection() as conn:
            cur = conn.cursor()
            try:
                cur.execute(
                    f"""
                    INSERT INTO products ({_PRODUCT_COLS})
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT(product_id) DO UPDATE SET
                        canonical_key = EXCLUDED.canonical_key,
                        canonical_name = EXCLUDED.canonical_name,
                        brand = EXCLUDED.brand,
                        model = EXCLUDED.model,
                        model_normalized = EXCLUDED.model_normalized,
                        category = EXCLUDED.category,
                        gtins_json = EXCLUDED.gtins_json,
                        mpn = EXCLUDED.mpn,
                        variant_axes_json = EXCLUDED.variant_axes_json,
                        updated_at = EXCLUDED.updated_at
                    """,
                    (
                        product.product_id,
                        product.canonical_key,
                        product.canonical_name,
                        product.brand,
                        product.model,
                        product.model_normalized,
                        product.category,
                        json.dumps(list(product.gtins), ensure_ascii=False),
                        product.mpn,
                        json.dumps(dict(product.variant_axes), ensure_ascii=False, sort_keys=True),
                        created_at,
                        updated_at,
                    ),
                )
                for alias_key, alias_type in aliases:
                    if alias_type not in ALIAS_TYPES:
                        raise ValueError(f"Unsupported alias_type: {alias_type!r}")
                    key = normalize_query_alias(alias_key) if alias_type == "query" else (alias_key or "").strip()
                    if not key:
                        continue
                    cur.execute(
                        """
                        INSERT INTO product_aliases (alias_key, alias_type, product_id, created_at)
                        VALUES (%s, %s, %s, %s)
                        ON CONFLICT(alias_key, alias_type) DO UPDATE SET
                            product_id = EXCLUDED.product_id
                        """,
                        (key, alias_type, product.product_id, now),
                    )
                cur.execute(
                    f"SELECT {_PRODUCT_COLS} FROM products WHERE product_id = %s",
                    (product.product_id,),
                )
                row = cur.fetchone()
                assert row is not None
                return _tuple_to_product(row)
            finally:
                cur.close()

    def save_run(self, run: RunRecord) -> None:
        created_at = run.created_at or _now_iso()
        with self._connection() as conn:
            cur = conn.cursor()
            try:
                cur.execute(
                    f"""
                    INSERT INTO runs ({_RUN_COLS})
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT(run_id) DO UPDATE SET
                        product_id = EXCLUDED.product_id,
                        query = EXCLUDED.query,
                        mode = EXCLUDED.mode,
                        duration_ms = EXCLUDED.duration_ms,
                        cost_usd = EXCLUDED.cost_usd,
                        verified_count = EXCLUDED.verified_count,
                        conflict_count = EXCLUDED.conflict_count,
                        unknown_count = EXCLUDED.unknown_count,
                        doc_json = EXCLUDED.doc_json,
                        trace_json = EXCLUDED.trace_json
                    """,
                    (
                        run.run_id,
                        run.product_id,
                        run.query,
                        run.mode,
                        run.duration_ms,
                        run.cost_usd,
                        run.verified_count,
                        run.conflict_count,
                        run.unknown_count,
                        run.doc_json,
                        run.trace_json,
                        created_at,
                    ),
                )
            finally:
                cur.close()

    def get_run(self, run_id: str) -> RunRecord | None:
        with self._connection() as conn:
            cur = conn.cursor()
            try:
                cur.execute(
                    f"SELECT {_RUN_COLS} FROM runs WHERE run_id = %s",
                    (run_id,),
                )
                row = cur.fetchone()
                return _tuple_to_run(row) if row is not None else None
            finally:
                cur.close()

    def list_runs(
        self,
        *,
        product_id: str | None = None,
        category: str | None = None,
        query_substr: str | None = None,
        limit: int = 50,
    ) -> list[RunRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if product_id is not None:
            clauses.append("r.product_id = %s")
            params.append(product_id)
        if category is not None and category.strip():
            cat = category.strip()
            cat_tok = f'%"{cat}"%'
            clauses.append(
                "(LOWER(COALESCE(p.category, '')) = LOWER(%s) "
                "OR LOWER(r.trace_json) LIKE LOWER(%s) "
                "OR LOWER(r.doc_json) LIKE LOWER(%s))"
            )
            params.extend([cat, cat_tok, cat_tok])
        if query_substr is not None and query_substr.strip():
            pat = f"%{query_substr.strip()}%"
            clauses.append(
                "(LOWER(r.query) LIKE LOWER(%s) "
                "OR LOWER(COALESCE(p.canonical_name, '')) LIKE LOWER(%s) "
                "OR LOWER(COALESCE(p.brand, '')) LIKE LOWER(%s) "
                "OR LOWER(COALESCE(p.model, '')) LIKE LOWER(%s))"
            )
            params.extend([pat, pat, pat, pat])
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, int(limit)))
        run_select = f"r.{_RUN_COLS.replace(', ', ', r.')}"
        with self._connection() as conn:
            cur = conn.cursor()
            try:
                cur.execute(
                    f"""
                    SELECT {run_select} FROM runs r
                    LEFT JOIN products p ON p.product_id = r.product_id
                    {where}
                    ORDER BY r.created_at DESC
                    LIMIT %s
                    """,
                    tuple(params),
                )
                return [_tuple_to_run(r) for r in cur.fetchall()]
            finally:
                cur.close()

    def update_run_doc(
        self,
        run_id: str,
        doc_json: str,
        *,
        product_id: str | None = None,
        verified_count: int | None = None,
        conflict_count: int | None = None,
        unknown_count: int | None = None,
        trace_json: str | None = None,
    ) -> RunRecord | None:
        sets = ["doc_json = %s"]
        params: list[Any] = [doc_json]
        if product_id is not None:
            sets.append("product_id = %s")
            params.append(product_id)
        if verified_count is not None:
            sets.append("verified_count = %s")
            params.append(int(verified_count))
        if conflict_count is not None:
            sets.append("conflict_count = %s")
            params.append(int(conflict_count))
        if unknown_count is not None:
            sets.append("unknown_count = %s")
            params.append(int(unknown_count))
        if trace_json is not None:
            sets.append("trace_json = %s")
            params.append(trace_json)
        params.append(run_id)
        with self._connection() as conn:
            cur = conn.cursor()
            try:
                cur.execute(
                    f"UPDATE runs SET {', '.join(sets)} WHERE run_id = %s",
                    tuple(params),
                )
                if cur.rowcount == 0:
                    return None
                cur.execute(
                    f"SELECT {_RUN_COLS} FROM runs WHERE run_id = %s",
                    (run_id,),
                )
                row = cur.fetchone()
                return _tuple_to_run(row) if row is not None else None
            finally:
                cur.close()

    def get_dashboard_totals(self) -> dict[str, Any]:
        with self._connection() as conn:
            cur = conn.cursor()
            try:
                cur.execute(
                    """
                    SELECT
                        COUNT(*),
                        COALESCE(AVG(duration_ms), 0.0),
                        COALESCE(SUM(cost_usd), 0.0),
                        COALESCE(SUM(verified_count), 0),
                        COALESCE(SUM(conflict_count), 0),
                        COALESCE(SUM(unknown_count), 0)
                    FROM runs
                    """
                )
                r_row = cur.fetchone()
                cur.execute("SELECT COUNT(*) FROM products")
                p_row = cur.fetchone()
            finally:
                cur.close()
        return {
            "runs_count": int(r_row[0]) if r_row else 0,
            "products_count": int(p_row[0]) if p_row else 0,
            "avg_duration_ms": float(r_row[1]) if r_row else 0.0,
            "total_cost_usd": float(r_row[2]) if r_row else 0.0,
            "verified_total": int(r_row[3]) if r_row else 0,
            "conflict_total": int(r_row[4]) if r_row else 0,
            "unknown_total": int(r_row[5]) if r_row else 0,
        }

    def load_ledger(
        self,
        category: str | None = None,
    ) -> list[tuple[str, str, str, float, float]]:
        with self._connection() as conn:
            cur = conn.cursor()
            try:
                if category is not None:
                    cur.execute(
                        "SELECT domain, category, field, alpha, beta FROM ledger_reliability WHERE category = %s",
                        (category,),
                    )
                else:
                    cur.execute("SELECT domain, category, field, alpha, beta FROM ledger_reliability")
                return [
                    (r[0], r[1], r[2], float(r[3]), float(r[4]))
                    for r in cur.fetchall()
                ]
            finally:
                cur.close()

    def list_ledger_entries(
        self,
        *,
        domain: str | None = None,
        category: str | None = None,
        field: str | None = None,
        min_samples: int = 1,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if domain is not None:
            clauses.append("domain = %s")
            params.append(domain)
        if category is not None:
            clauses.append("category = %s")
            params.append(category)
        if field is not None:
            clauses.append("field = %s")
            params.append(field)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = (
            f"SELECT domain, category, field, alpha, beta, updated_at "
            f"FROM ledger_reliability {where} ORDER BY (alpha + beta) DESC, domain ASC"
        )
        with self._connection() as conn:
            cur = conn.cursor()
            try:
                cur.execute(sql, tuple(params))
                rows = cur.fetchall()
            finally:
                cur.close()
        out: list[dict[str, Any]] = []
        for r in rows:
            alpha = float(r[3])
            beta = float(r[4])
            samples = max(0, int(round(alpha + beta - 2.0)))
            if samples < min_samples:
                continue
            out.append(
                {
                    "domain": r[0],
                    "category": r[1],
                    "field": r[2],
                    "alpha": alpha,
                    "beta": beta,
                    "reliability": alpha / (alpha + beta) if (alpha + beta) > 0 else 0.5,
                    "samples": samples,
                    "updated_at": r[5],
                }
            )
            if len(out) >= max(1, int(limit)):
                break
        return out

    def merge_ledger_deltas(
        self,
        deltas: Mapping[tuple[str, str, str], tuple[float, float]],
    ) -> None:
        if not deltas:
            return
        now = _now_iso()
        with self._connection() as conn:
            cur = conn.cursor()
            try:
                for (domain, category, fld), (d_alpha, d_beta) in deltas.items():
                    if d_alpha == 0.0 and d_beta == 0.0:
                        continue
                    cur.execute(
                        """
                        INSERT INTO ledger_reliability (domain, category, field, alpha, beta, updated_at)
                        VALUES (%s, %s, %s, %s, %s, %s)
                        ON CONFLICT(domain, category, field) DO UPDATE SET
                            alpha = ledger_reliability.alpha + EXCLUDED.alpha - 1.0,
                            beta = ledger_reliability.beta + EXCLUDED.beta - 1.0,
                            updated_at = EXCLUDED.updated_at
                        """,
                        (domain, category, fld, 1.0 + float(d_alpha), 1.0 + float(d_beta), now),
                    )
            finally:
                cur.close()

    def update_query_template_stats(
        self,
        stats: Sequence[tuple[str, str, int, int]],
    ) -> None:
        if not stats:
            return
        now = _now_iso()
        with self._connection() as conn:
            cur = conn.cursor()
            try:
                for template_id, category, hits, attempts in stats:
                    cur.execute(
                        """
                        INSERT INTO query_template_stats (template_id, category, hits, attempts, updated_at)
                        VALUES (%s, %s, %s, %s, %s)
                        ON CONFLICT(template_id, category) DO UPDATE SET
                            hits = query_template_stats.hits + EXCLUDED.hits,
                            attempts = query_template_stats.attempts + EXCLUDED.attempts,
                            updated_at = EXCLUDED.updated_at
                        """,
                        (template_id, category, int(hits), int(attempts), now),
                    )
            finally:
                cur.close()

    def get_query_template_stats(
        self,
        category: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        with self._connection() as conn:
            cur = conn.cursor()
            try:
                if category is not None:
                    cur.execute(
                        """
                        SELECT template_id, category, hits, attempts, updated_at
                        FROM query_template_stats
                        WHERE category = %s
                        ORDER BY hits DESC, attempts DESC, template_id ASC
                        LIMIT %s
                        """,
                        (category, max(1, int(limit))),
                    )
                else:
                    cur.execute(
                        """
                        SELECT template_id, category, hits, attempts, updated_at
                        FROM query_template_stats
                        ORDER BY hits DESC, attempts DESC, template_id ASC
                        LIMIT %s
                        """,
                        (max(1, int(limit)),),
                    )
                rows = cur.fetchall()
            finally:
                cur.close()
        return [
            {
                "template_id": r[0],
                "category": r[1],
                "hits": int(r[2]),
                "attempts": int(r[3]),
                "hit_rate": (int(r[2]) / int(r[3])) if int(r[3]) > 0 else 0.0,
                "updated_at": r[4],
            }
            for r in rows
        ]

    def record_extra_keys(
        self,
        items: Sequence[tuple[str, str, str, Any, str]],
    ) -> None:
        if not items:
            return
        with self._connection() as conn:
            cur = conn.cursor()
            try:
                for category, raw_key, normalized_key, sample_value, last_seen_at in items:
                    ts = last_seen_at or _now_iso()
                    cur.execute(
                        "SELECT sample_values_json FROM extra_key_stats WHERE category = %s AND normalized_key = %s",
                        (category, normalized_key),
                    )
                    row = cur.fetchone()
                    existing_samples = json.loads(row[0]) if row is not None else []
                    merged_samples = _merge_sample_values(list(existing_samples), sample_value)
                    cur.execute(
                        """
                        INSERT INTO extra_key_stats (
                            category, normalized_key, raw_key, seen_count, sample_values_json, last_seen_at
                        ) VALUES (%s, %s, %s, 1, %s, %s)
                        ON CONFLICT(category, normalized_key) DO UPDATE SET
                            raw_key = EXCLUDED.raw_key,
                            seen_count = extra_key_stats.seen_count + 1,
                            sample_values_json = EXCLUDED.sample_values_json,
                            last_seen_at = EXCLUDED.last_seen_at
                        """,
                        (
                            category,
                            normalized_key,
                            raw_key,
                            json.dumps(merged_samples, ensure_ascii=False, default=str),
                            ts,
                        ),
                    )
            finally:
                cur.close()

    def get_extra_key_stats(
        self,
        category: str | None = None,
        *,
        min_seen: int = 1,
        limit: int = 100,
    ) -> list[ExtraKeyStat]:
        with self._connection() as conn:
            cur = conn.cursor()
            try:
                if category is not None:
                    cur.execute(
                        """
                        SELECT category, normalized_key, raw_key, seen_count, sample_values_json, last_seen_at
                        FROM extra_key_stats
                        WHERE category = %s AND seen_count >= %s
                        ORDER BY seen_count DESC, last_seen_at DESC
                        LIMIT %s
                        """,
                        (category, max(1, int(min_seen)), max(1, int(limit))),
                    )
                else:
                    cur.execute(
                        """
                        SELECT category, normalized_key, raw_key, seen_count, sample_values_json, last_seen_at
                        FROM extra_key_stats
                        WHERE seen_count >= %s
                        ORDER BY seen_count DESC, last_seen_at DESC
                        LIMIT %s
                        """,
                        (max(1, int(min_seen)), max(1, int(limit))),
                    )
                rows = cur.fetchall()
            finally:
                cur.close()
        return [
            ExtraKeyStat(
                category=r[0],
                normalized_key=r[1],
                raw_key=r[2],
                seen_count=int(r[3]),
                sample_values=tuple(json.loads(r[4] or "[]")),
                last_seen_at=r[5],
            )
            for r in rows
        ]
