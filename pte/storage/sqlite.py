"""SQLite storage backend for Product Truth Engine."""
from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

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


def _row_to_product(row: sqlite3.Row) -> ProductRecord:
    return ProductRecord(
        product_id=row["product_id"],
        canonical_key=row["canonical_key"],
        canonical_name=row["canonical_name"],
        brand=row["brand"],
        model=row["model"],
        model_normalized=row["model_normalized"],
        category=row["category"],
        gtins=tuple(json.loads(row["gtins_json"] or "[]")),
        mpn=row["mpn"],
        variant_axes=dict(json.loads(row["variant_axes_json"] or "{}")),
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _row_to_run(row: sqlite3.Row) -> RunRecord:
    return RunRecord(
        run_id=row["run_id"],
        product_id=row["product_id"],
        query=row["query"],
        mode=row["mode"],
        duration_ms=row["duration_ms"],
        cost_usd=row["cost_usd"],
        verified_count=row["verified_count"],
        conflict_count=row["conflict_count"],
        unknown_count=row["unknown_count"],
        doc_json=row["doc_json"],
        trace_json=row["trace_json"],
        created_at=row["created_at"],
    )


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


class SQLiteStorage:
    """Thread-safe SQLite implementation of :class:`PTEStorage`."""

    def __init__(self, path: str | Path = ":memory:") -> None:
        raw = str(path)
        if raw.startswith("sqlite:///"):
            raw = raw[len("sqlite:///") :]
        elif raw.startswith("sqlite://"):
            raw = raw[len("sqlite://") :]
        self.path = raw or ":memory:"
        self._is_memory = self.path == ":memory:"
        if not self._is_memory:
            Path(self.path).expanduser().parent.mkdir(parents=True, exist_ok=True)
            self.path = str(Path(self.path).expanduser())
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            if not self._is_memory:
                self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._conn.execute("PRAGMA busy_timeout=5000;")
        self.init_schema()

    def init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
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
                );
                CREATE INDEX IF NOT EXISTS idx_products_canonical_key ON products(canonical_key);

                CREATE TABLE IF NOT EXISTS product_aliases (
                    alias_key TEXT NOT NULL,
                    alias_type TEXT NOT NULL CHECK (alias_type IN ('gtin', 'mpn', 'canonical', 'query')),
                    product_id TEXT NOT NULL REFERENCES products(product_id) ON DELETE CASCADE,
                    created_at TEXT NOT NULL,
                    UNIQUE(alias_key, alias_type)
                );
                CREATE INDEX IF NOT EXISTS idx_product_aliases_product_id ON product_aliases(product_id);

                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    product_id TEXT REFERENCES products(product_id) ON DELETE SET NULL,
                    query TEXT NOT NULL DEFAULT '',
                    mode TEXT NOT NULL DEFAULT 'balanced',
                    duration_ms INTEGER NOT NULL DEFAULT 0,
                    cost_usd REAL NOT NULL DEFAULT 0.0,
                    verified_count INTEGER NOT NULL DEFAULT 0,
                    conflict_count INTEGER NOT NULL DEFAULT 0,
                    unknown_count INTEGER NOT NULL DEFAULT 0,
                    doc_json TEXT NOT NULL DEFAULT '{}',
                    trace_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_runs_product_id ON runs(product_id);
                CREATE INDEX IF NOT EXISTS idx_runs_created_at ON runs(created_at DESC);

                CREATE TABLE IF NOT EXISTS ledger_reliability (
                    domain TEXT NOT NULL,
                    category TEXT NOT NULL,
                    field TEXT NOT NULL,
                    alpha REAL NOT NULL DEFAULT 1.0,
                    beta REAL NOT NULL DEFAULT 1.0,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (domain, category, field)
                );

                CREATE TABLE IF NOT EXISTS query_template_stats (
                    template_id TEXT NOT NULL,
                    category TEXT NOT NULL,
                    hits INTEGER NOT NULL DEFAULT 0,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (template_id, category)
                );

                CREATE TABLE IF NOT EXISTS extra_key_stats (
                    category TEXT NOT NULL,
                    normalized_key TEXT NOT NULL,
                    raw_key TEXT NOT NULL,
                    seen_count INTEGER NOT NULL DEFAULT 0,
                    sample_values_json TEXT NOT NULL DEFAULT '[]',
                    last_seen_at TEXT NOT NULL,
                    PRIMARY KEY (category, normalized_key)
                );
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _find_by_alias(
        self,
        alias_type: str,
        alias_key: str,
        required_variant_axes: Mapping[str, str] | None,
    ) -> ProductRecord | None:
        row = self._conn.execute(
            """
            SELECT p.* FROM products p
            JOIN product_aliases a ON a.product_id = p.product_id
            WHERE a.alias_type = ? AND a.alias_key = ?
            LIMIT 1
            """,
            (alias_type, alias_key),
        ).fetchone()
        if row is None:
            return None
        rec = _row_to_product(row)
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
        with self._lock:
            for g in gtins:
                gk = (g or "").strip()
                if not gk:
                    continue
                rec = self._find_by_alias("gtin", gk, required_variant_axes)
                if rec is not None:
                    return rec

            if mpn and mpn.strip():
                mk = mpn.strip().lower()
                rec = self._find_by_alias("mpn", mk, required_variant_axes)
                if rec is None:
                    rec = self._find_by_alias("mpn", mpn.strip(), required_variant_axes)
                if rec is not None:
                    return rec

            if canonical_key and canonical_key.strip():
                ck = canonical_key.strip()
                rec = self._find_by_alias("canonical", ck, required_variant_axes)
                if rec is not None:
                    return rec
                row = self._conn.execute(
                    "SELECT * FROM products WHERE canonical_key = ? LIMIT 1",
                    (ck,),
                ).fetchone()
                if row is not None:
                    cand = _row_to_product(row)
                    if variant_axes_compatible(cand.variant_axes, required_variant_axes):
                        return cand

            if query and query.strip():
                qk = normalize_query_alias(query)
                rec = self._find_by_alias("query", qk, required_variant_axes)
                if rec is not None:
                    return rec

            return None

    def get_product(self, product_id: str) -> ProductRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM products WHERE product_id = ?",
                (product_id,),
            ).fetchone()
            return _row_to_product(row) if row is not None else None

    def upsert_product(
        self,
        product: ProductRecord,
        aliases: Sequence[tuple[str, str]],
    ) -> ProductRecord:
        now = _now_iso()
        created_at = product.created_at or now
        updated_at = product.updated_at or now
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO products (
                    product_id, canonical_key, canonical_name, brand, model,
                    model_normalized, category, gtins_json, mpn, variant_axes_json,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(product_id) DO UPDATE SET
                    canonical_key = excluded.canonical_key,
                    canonical_name = excluded.canonical_name,
                    brand = excluded.brand,
                    model = excluded.model,
                    model_normalized = excluded.model_normalized,
                    category = excluded.category,
                    gtins_json = excluded.gtins_json,
                    mpn = excluded.mpn,
                    variant_axes_json = excluded.variant_axes_json,
                    updated_at = excluded.updated_at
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
                self._conn.execute(
                    """
                    INSERT INTO product_aliases (alias_key, alias_type, product_id, created_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(alias_key, alias_type) DO UPDATE SET
                        product_id = excluded.product_id
                    """,
                    (key, alias_type, product.product_id, now),
                )
            self._conn.commit()
            row = self._conn.execute(
                "SELECT * FROM products WHERE product_id = ?",
                (product.product_id,),
            ).fetchone()
            assert row is not None
            return _row_to_product(row)

    def save_run(self, run: RunRecord) -> None:
        created_at = run.created_at or _now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO runs (
                    run_id, product_id, query, mode, duration_ms, cost_usd,
                    verified_count, conflict_count, unknown_count,
                    doc_json, trace_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    product_id = excluded.product_id,
                    query = excluded.query,
                    mode = excluded.mode,
                    duration_ms = excluded.duration_ms,
                    cost_usd = excluded.cost_usd,
                    verified_count = excluded.verified_count,
                    conflict_count = excluded.conflict_count,
                    unknown_count = excluded.unknown_count,
                    doc_json = excluded.doc_json,
                    trace_json = excluded.trace_json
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
            self._conn.commit()

    def get_run(self, run_id: str) -> RunRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            return _row_to_run(row) if row is not None else None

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
            clauses.append("r.product_id = ?")
            params.append(product_id)
        if category is not None and category.strip():
            cat = category.strip()
            cat_tok = f'%"{cat}"%'
            clauses.append(
                "(LOWER(COALESCE(p.category, '')) = LOWER(?) "
                "OR LOWER(r.trace_json) LIKE LOWER(?) "
                "OR LOWER(r.doc_json) LIKE LOWER(?))"
            )
            params.extend([cat, cat_tok, cat_tok])
        if query_substr is not None and query_substr.strip():
            pat = f"%{query_substr.strip()}%"
            clauses.append(
                "(LOWER(r.query) LIKE LOWER(?) "
                "OR LOWER(COALESCE(p.canonical_name, '')) LIKE LOWER(?) "
                "OR LOWER(COALESCE(p.brand, '')) LIKE LOWER(?) "
                "OR LOWER(COALESCE(p.model, '')) LIKE LOWER(?))"
            )
            params.extend([pat, pat, pat, pat])
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, int(limit)))
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT r.* FROM runs r
                LEFT JOIN products p ON p.product_id = r.product_id
                {where}
                ORDER BY r.created_at DESC
                LIMIT ?
                """,
                params,
            ).fetchall()
            return [_row_to_run(r) for r in rows]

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
        sets = ["doc_json = ?"]
        params: list[Any] = [doc_json]
        if product_id is not None:
            sets.append("product_id = ?")
            params.append(product_id)
        if verified_count is not None:
            sets.append("verified_count = ?")
            params.append(int(verified_count))
        if conflict_count is not None:
            sets.append("conflict_count = ?")
            params.append(int(conflict_count))
        if unknown_count is not None:
            sets.append("unknown_count = ?")
            params.append(int(unknown_count))
        if trace_json is not None:
            sets.append("trace_json = ?")
            params.append(trace_json)
        params.append(run_id)
        with self._lock:
            cur = self._conn.execute(
                f"UPDATE runs SET {', '.join(sets)} WHERE run_id = ?",
                params,
            )
            if cur.rowcount == 0:
                return None
            self._conn.commit()
            row = self._conn.execute(
                "SELECT * FROM runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            return _row_to_run(row) if row is not None else None

    def get_dashboard_totals(self) -> dict[str, Any]:
        with self._lock:
            r_row = self._conn.execute(
                """
                SELECT
                    COUNT(*) AS runs_count,
                    COALESCE(AVG(duration_ms), 0.0) AS avg_duration_ms,
                    COALESCE(SUM(cost_usd), 0.0) AS total_cost_usd,
                    COALESCE(SUM(verified_count), 0) AS verified_total,
                    COALESCE(SUM(conflict_count), 0) AS conflict_total,
                    COALESCE(SUM(unknown_count), 0) AS unknown_total
                FROM runs
                """
            ).fetchone()
            p_row = self._conn.execute("SELECT COUNT(*) AS products_count FROM products").fetchone()
        return {
            "runs_count": int(r_row["runs_count"]) if r_row else 0,
            "products_count": int(p_row["products_count"]) if p_row else 0,
            "avg_duration_ms": float(r_row["avg_duration_ms"]) if r_row else 0.0,
            "total_cost_usd": float(r_row["total_cost_usd"]) if r_row else 0.0,
            "verified_total": int(r_row["verified_total"]) if r_row else 0,
            "conflict_total": int(r_row["conflict_total"]) if r_row else 0,
            "unknown_total": int(r_row["unknown_total"]) if r_row else 0,
        }

    def load_ledger(
        self,
        category: str | None = None,
    ) -> list[tuple[str, str, str, float, float]]:
        with self._lock:
            if category is not None:
                rows = self._conn.execute(
                    "SELECT domain, category, field, alpha, beta FROM ledger_reliability WHERE category = ?",
                    (category,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT domain, category, field, alpha, beta FROM ledger_reliability"
                ).fetchall()
            return [
                (r["domain"], r["category"], r["field"], float(r["alpha"]), float(r["beta"]))
                for r in rows
            ]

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
            clauses.append("domain = ?")
            params.append(domain)
        if category is not None:
            clauses.append("category = ?")
            params.append(category)
        if field is not None:
            clauses.append("field = ?")
            params.append(field)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = (
            f"SELECT domain, category, field, alpha, beta, updated_at "
            f"FROM ledger_reliability {where} ORDER BY (alpha + beta) DESC, domain ASC"
        )
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            alpha = float(r["alpha"])
            beta = float(r["beta"])
            samples = max(0, int(round(alpha + beta - 2.0)))
            if samples < min_samples:
                continue
            out.append(
                {
                    "domain": r["domain"],
                    "category": r["category"],
                    "field": r["field"],
                    "alpha": alpha,
                    "beta": beta,
                    "reliability": alpha / (alpha + beta) if (alpha + beta) > 0 else 0.5,
                    "samples": samples,
                    "updated_at": r["updated_at"],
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
        with self._lock:
            for (domain, category, fld), (d_alpha, d_beta) in deltas.items():
                if d_alpha == 0.0 and d_beta == 0.0:
                    continue
                self._conn.execute(
                    """
                    INSERT INTO ledger_reliability (domain, category, field, alpha, beta, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(domain, category, field) DO UPDATE SET
                        alpha = alpha + excluded.alpha - 1.0,
                        beta = beta + excluded.beta - 1.0,
                        updated_at = excluded.updated_at
                    """,
                    (domain, category, fld, 1.0 + float(d_alpha), 1.0 + float(d_beta), now),
                )
            self._conn.commit()

    def update_query_template_stats(
        self,
        stats: Sequence[tuple[str, str, int, int]],
    ) -> None:
        if not stats:
            return
        now = _now_iso()
        with self._lock:
            for template_id, category, hits, attempts in stats:
                self._conn.execute(
                    """
                    INSERT INTO query_template_stats (template_id, category, hits, attempts, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(template_id, category) DO UPDATE SET
                        hits = hits + excluded.hits,
                        attempts = attempts + excluded.attempts,
                        updated_at = excluded.updated_at
                    """,
                    (template_id, category, int(hits), int(attempts), now),
                )
            self._conn.commit()

    def get_query_template_stats(
        self,
        category: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        with self._lock:
            if category is not None:
                rows = self._conn.execute(
                    """
                    SELECT template_id, category, hits, attempts, updated_at
                    FROM query_template_stats
                    WHERE category = ?
                    ORDER BY hits DESC, attempts DESC, template_id ASC
                    LIMIT ?
                    """,
                    (category, max(1, int(limit))),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT template_id, category, hits, attempts, updated_at
                    FROM query_template_stats
                    ORDER BY hits DESC, attempts DESC, template_id ASC
                    LIMIT ?
                    """,
                    (max(1, int(limit)),),
                ).fetchall()
        return [
            {
                "template_id": r["template_id"],
                "category": r["category"],
                "hits": int(r["hits"]),
                "attempts": int(r["attempts"]),
                "hit_rate": (int(r["hits"]) / int(r["attempts"])) if int(r["attempts"]) > 0 else 0.0,
                "updated_at": r["updated_at"],
            }
            for r in rows
        ]

    def record_extra_keys(
        self,
        items: Sequence[tuple[str, str, str, Any, str]],
    ) -> None:
        if not items:
            return
        with self._lock:
            for category, raw_key, normalized_key, sample_value, last_seen_at in items:
                ts = last_seen_at or _now_iso()
                row = self._conn.execute(
                    "SELECT sample_values_json FROM extra_key_stats WHERE category = ? AND normalized_key = ?",
                    (category, normalized_key),
                ).fetchone()
                existing_samples = json.loads(row["sample_values_json"]) if row is not None else []
                merged_samples = _merge_sample_values(list(existing_samples), sample_value)
                self._conn.execute(
                    """
                    INSERT INTO extra_key_stats (
                        category, normalized_key, raw_key, seen_count, sample_values_json, last_seen_at
                    ) VALUES (?, ?, ?, 1, ?, ?)
                    ON CONFLICT(category, normalized_key) DO UPDATE SET
                        raw_key = excluded.raw_key,
                        seen_count = seen_count + 1,
                        sample_values_json = excluded.sample_values_json,
                        last_seen_at = excluded.last_seen_at
                    """,
                    (
                        category,
                        normalized_key,
                        raw_key,
                        json.dumps(merged_samples, ensure_ascii=False, default=str),
                        ts,
                    ),
                )
            self._conn.commit()

    def get_extra_key_stats(
        self,
        category: str | None = None,
        *,
        min_seen: int = 1,
        limit: int = 100,
    ) -> list[ExtraKeyStat]:
        with self._lock:
            if category is not None:
                rows = self._conn.execute(
                    """
                    SELECT category, normalized_key, raw_key, seen_count, sample_values_json, last_seen_at
                    FROM extra_key_stats
                    WHERE category = ? AND seen_count >= ?
                    ORDER BY seen_count DESC, last_seen_at DESC
                    LIMIT ?
                    """,
                    (category, max(1, int(min_seen)), max(1, int(limit))),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT category, normalized_key, raw_key, seen_count, sample_values_json, last_seen_at
                    FROM extra_key_stats
                    WHERE seen_count >= ?
                    ORDER BY seen_count DESC, last_seen_at DESC
                    LIMIT ?
                    """,
                    (max(1, int(min_seen)), max(1, int(limit))),
                ).fetchall()
        return [
            ExtraKeyStat(
                category=r["category"],
                normalized_key=r["normalized_key"],
                raw_key=r["raw_key"],
                seen_count=int(r["seen_count"]),
                sample_values=tuple(json.loads(r["sample_values_json"] or "[]")),
                last_seen_at=r["last_seen_at"],
            )
            for r in rows
        ]
