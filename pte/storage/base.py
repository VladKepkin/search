"""Storage protocol, records, and alias helpers for Product Truth Engine."""
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

_WS_RE = re.compile(r"\s+")

ALIAS_TYPES = ("gtin", "mpn", "canonical", "query")


def normalize_query_alias(query: str) -> str:
    """Lowercase, collapse whitespace, and strip a query string for alias lookup."""
    return _WS_RE.sub(" ", (query or "").strip().lower())


def make_canonical_alias(
    brand: str | None,
    model_norm: str | None,
    variant_axes: Mapping[str, str] | None = None,
) -> str | None:
    """Build a canonical product alias including sorted variant axes.

    Format: ``brand:model_norm`` or ``brand:model_norm:axis1=val1|axis2=val2``.
    Returns ``None`` when ``model_norm`` is empty after normalization.
    """
    brand_part = normalize_query_alias(brand or "")
    model_part = normalize_query_alias(model_norm or "")
    if not model_part:
        return None
    base = f"{brand_part}:{model_part}"
    if not variant_axes:
        return base
    items: list[str] = []
    for k, v in sorted(variant_axes.items(), key=lambda kv: normalize_query_alias(str(kv[0]))):
        nk = normalize_query_alias(str(k))
        nv = normalize_query_alias(str(v))
        if nk and nv:
            items.append(f"{nk}={nv}")
    if not items:
        return base
    return f"{base}:{'|'.join(items)}"


def variant_axes_compatible(
    existing: Mapping[str, str] | None,
    required: Mapping[str, str] | None,
) -> bool:
    """Return True if no axis present in both ``existing`` and ``required`` conflicts."""
    if not required or not existing:
        return True
    norm_existing = {
        normalize_query_alias(str(k)): normalize_query_alias(str(v))
        for k, v in existing.items()
        if normalize_query_alias(str(k)) and normalize_query_alias(str(v))
    }
    for k, v in required.items():
        nk = normalize_query_alias(str(k))
        nv = normalize_query_alias(str(v))
        if not nk or not nv:
            continue
        if nk in norm_existing and norm_existing[nk] != nv:
            return False
    return True


@dataclass(frozen=True)
class ProductRecord:
    product_id: str
    canonical_key: str | None = None
    canonical_name: str = ""
    brand: str | None = None
    model: str | None = None
    model_normalized: str | None = None
    category: str = "other"
    gtins: tuple[str, ...] = ()
    mpn: str | None = None
    variant_axes: dict[str, str] = field(default_factory=dict)
    created_at: str = ""
    updated_at: str = ""


@dataclass(frozen=True)
class RunRecord:
    run_id: str
    product_id: str | None = None
    query: str = ""
    mode: str = "balanced"
    duration_ms: int = 0
    cost_usd: float = 0.0
    verified_count: int = 0
    conflict_count: int = 0
    unknown_count: int = 0
    doc_json: str = "{}"
    trace_json: str = "{}"
    created_at: str = ""


@dataclass(frozen=True)
class ExtraKeyStat:
    category: str
    normalized_key: str
    raw_key: str
    seen_count: int
    sample_values: tuple[Any, ...] = ()
    last_seen_at: str = ""


@runtime_checkable
class PTEStorage(Protocol):
    def init_schema(self) -> None: ...

    def close(self) -> None: ...

    def find_product(
        self,
        *,
        gtins: Sequence[str] = (),
        mpn: str | None = None,
        query: str | None = None,
        canonical_key: str | None = None,
        required_variant_axes: Mapping[str, str] | None = None,
    ) -> ProductRecord | None: ...

    def get_product(self, product_id: str) -> ProductRecord | None: ...

    def upsert_product(
        self,
        product: ProductRecord,
        aliases: Sequence[tuple[str, str]],
    ) -> ProductRecord: ...

    def save_run(self, run: RunRecord) -> None: ...

    def get_run(self, run_id: str) -> RunRecord | None: ...

    def list_runs(
        self,
        *,
        product_id: str | None = None,
        category: str | None = None,
        query_substr: str | None = None,
        limit: int = 50,
    ) -> list[RunRecord]: ...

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
    ) -> RunRecord | None: ...

    def get_dashboard_totals(self) -> dict[str, Any]: ...

    def load_ledger(
        self,
        category: str | None = None,
    ) -> list[tuple[str, str, str, float, float]]: ...

    def list_ledger_entries(
        self,
        *,
        domain: str | None = None,
        category: str | None = None,
        field: str | None = None,
        min_samples: int = 1,
        limit: int = 100,
    ) -> list[dict[str, Any]]: ...

    def merge_ledger_deltas(
        self,
        deltas: Mapping[tuple[str, str, str], tuple[float, float]],
    ) -> None: ...

    def update_query_template_stats(
        self,
        stats: Sequence[tuple[str, str, int, int]],
    ) -> None: ...

    def get_query_template_stats(
        self,
        category: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]: ...

    def record_extra_keys(
        self,
        items: Sequence[tuple[str, str, str, Any, str]],
    ) -> None: ...

    def get_extra_key_stats(
        self,
        category: str | None = None,
        *,
        min_seen: int = 1,
        limit: int = 100,
    ) -> list[ExtraKeyStat]: ...
