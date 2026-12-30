"""Persistent storage layer for Product Truth Engine."""
from __future__ import annotations

import os
from pathlib import Path

from .base import (
    ExtraKeyStat,
    ProductRecord,
    PTEStorage,
    RunRecord,
    make_canonical_alias,
    normalize_query_alias,
)
from .postgres import PostgresStorage
from .sqlite import SQLiteStorage


def create_storage(
    dsn_or_path: str | Path | None = None,
    *,
    cache_dir: str | Path = ".pte_cache",
) -> PTEStorage:
    """Create a storage backend from a DSN, filesystem path, or ``PTE_DATABASE_URL``."""
    target = str(dsn_or_path) if dsn_or_path is not None else (os.getenv("PTE_DATABASE_URL") or "").strip()
    if not target:
        target = str(Path(cache_dir) / "pte.db")
    lower = target.lower()
    if lower.startswith("postgresql://") or lower.startswith("postgres://"):
        return PostgresStorage(target)
    return SQLiteStorage(target)


__all__ = [
    "ExtraKeyStat",
    "PTEStorage",
    "PostgresStorage",
    "ProductRecord",
    "RunRecord",
    "SQLiteStorage",
    "create_storage",
    "make_canonical_alias",
    "normalize_query_alias",
]
