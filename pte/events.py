"""Structured pipeline events, async/sync EventSink, and compact RunTraceBuilder."""
from __future__ import annotations

import asyncio
import inspect
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal

EventType = Literal[
    "run_started",
    "pkg_hit",
    "stage_changed",
    "query_dispatched",
    "page_fetched",
    "page_rejected",
    "round_completed",
    "conflict_judged",
    "truth_resolved",
    "run_completed",
    "run_error",
]

RejectReason = Literal[
    "sibling",
    "variant_mismatch",
    "challenge",
    "copy_chain",
    "negative_evidence",
    "low_match",
    "fetch_failed",
]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True, slots=True)
class PipelineEvent:
    type: EventType
    run_id: str
    seq: int
    ts: str
    stage: str | None = None
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "run_id": self.run_id,
            "seq": self.seq,
            "ts": self.ts,
            "stage": self.stage,
            "data": self.data,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, default=str)


EventCallback = Callable[[PipelineEvent], Any]
LegacyEventCallback = Callable[[str, dict[str, Any]], Any]
AnyEventCallback = EventCallback | LegacyEventCallback | Callable[[PipelineEvent], Awaitable[Any]] | Callable[[str, dict[str, Any]], Awaitable[Any]]


def _detect_legacy_callback(callback: AnyEventCallback) -> bool:
    """Return True if callback expects (event_type, data), False for single (event) arg."""
    try:
        sig = inspect.signature(callback)
    except (TypeError, ValueError):
        return False

    params = list(sig.parameters.values())
    if not params:
        return False

    positional = [
        p for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    required_positional = [p for p in positional if p.default is inspect.Parameter.empty]
    if len(required_positional) >= 2:
        return True
    if len(required_positional) == 1:
        return False
    return len(positional) >= 2


class EventSink:
    """Dispatches PipelineEvent instances to a sync/async single-arg or legacy two-arg callback."""

    def __init__(self, run_id: str, callback: AnyEventCallback | None = None):
        self.run_id = run_id
        self.callback = callback
        self.seq = 0
        self.callback_errors = 0
        self._legacy = _detect_legacy_callback(callback) if callback is not None else False

    async def emit(
        self,
        event_type: EventType,
        data: dict[str, Any] | None = None,
        *,
        stage: str | None = None,
    ) -> PipelineEvent | None:
        if self.callback is None:
            return None

        self.seq += 1
        event = PipelineEvent(
            type=event_type,
            run_id=self.run_id,
            seq=self.seq,
            ts=_utc_now_iso(),
            stage=stage,
            data=dict(data) if data else {},
        )

        try:
            if self._legacy:
                result = self.callback(event.type, event.data)  # type: ignore[call-arg]
            else:
                result = self.callback(event)  # type: ignore[call-arg]
            if inspect.isawaitable(result):
                await result
        except asyncio.CancelledError:
            raise
        except Exception:
            self.callback_errors += 1

        return event


class RunTraceBuilder:
    """Accumulates a compact, JSON-serializable run_trace (schema_version=1)."""

    def __init__(
        self,
        run_id: str,
        query: str,
        mode: str = "standard",
        category: str = "generic",
    ):
        self.schema_version = 1
        self.run_id = run_id
        self.query = query
        self.mode = mode
        self.category = category
        self.served_from_pkg = False
        self.pkg_product_id: str | None = None
        self.queries: list[dict[str, Any]] = []
        self.fetched_pages: list[dict[str, Any]] = []
        self.rejected_pages: list[dict[str, Any]] = []
        self.copy_clusters: dict[str, Any] = {}
        self.rounds_summary: list[dict[str, Any]] = []
        self.judge_decisions: list[dict[str, Any]] = []
        self.field_evidence_summary: dict[str, Any] = {}
        self.warnings: list[str] = []
        self.connectors_failed: list[str] = []
        self.log: list[str] = []

    def record_query(
        self,
        query: str,
        *,
        connector: str | None = None,
        purpose: str | None = None,
        lang: str | None = None,
        template_id: str | None = None,
        target_field: str | None = None,
        hits: int | None = None,
        round_num: int | None = None,
    ) -> None:
        entry: dict[str, Any] = {"query": query}
        if connector is not None:
            entry["connector"] = connector
        if purpose is not None:
            entry["purpose"] = purpose
        if lang is not None:
            entry["lang"] = lang
        if template_id is not None:
            entry["template_id"] = template_id
        if target_field is not None:
            entry["target_field"] = target_field
        if hits is not None:
            entry["hits"] = hits
        if round_num is not None:
            entry["round"] = round_num
        self.queries.append(entry)

    def record_fetched(
        self,
        url: str,
        *,
        domain: str | None = None,
        tier: str | None = None,
        status: int | None = None,
        mime: str | None = None,
        from_cache: bool = False,
        entity_match: float | None = None,
        claims_count: int | None = None,
        cluster: str | None = None,
    ) -> None:
        entry: dict[str, Any] = {"url": url, "from_cache": from_cache}
        if domain is not None:
            entry["domain"] = domain
        if tier is not None:
            entry["tier"] = tier
        if status is not None:
            entry["status"] = status
        if mime is not None:
            entry["mime"] = mime
        if entity_match is not None:
            entry["entity_match"] = round(entity_match, 3)
        if claims_count is not None:
            entry["claims_count"] = claims_count
        if cluster is not None:
            entry["cluster"] = cluster
        self.fetched_pages.append(entry)

    def record_rejected(
        self,
        url: str,
        reason: str,
        detail: str = "",
        *,
        status_code: int | None = None,
        score: float | None = None,
    ) -> None:
        entry: dict[str, Any] = {"url": url, "reason": reason}
        if detail:
            entry["detail"] = detail[:240]
        if status_code is not None:
            entry["status_code"] = status_code
        if score is not None:
            entry["score"] = round(score, 3)
        self.rejected_pages.append(entry)

    def record_round(
        self,
        round_num: int | str,
        summary: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        entry: dict[str, Any] = {"round": round_num}
        if summary:
            entry.update(summary)
        if kwargs:
            entry.update(kwargs)
        self.rounds_summary.append(entry)

    def record_judge(
        self,
        field_key: str,
        decision: str,
        *,
        chosen_value: Any = None,
        status: str | None = None,
        confidence: float | None = None,
        reason: str | None = None,
        candidates_count: int | None = None,
    ) -> None:
        entry: dict[str, Any] = {"field": field_key, "decision": decision}
        if chosen_value is not None:
            entry["chosen_value"] = chosen_value
        if status is not None:
            entry["status"] = status
        if confidence is not None:
            entry["confidence"] = confidence
        if reason is not None:
            entry["reason"] = reason
        if candidates_count is not None:
            entry["candidates_count"] = candidates_count
        self.judge_decisions.append(entry)

    def build(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "query": self.query,
            "mode": self.mode,
            "category": self.category,
            "served_from_pkg": self.served_from_pkg,
            "pkg_product_id": self.pkg_product_id,
            "queries": self.queries,
            "fetched_pages": self.fetched_pages,
            "rejected_pages": self.rejected_pages,
            "copy_clusters": self.copy_clusters,
            "rounds_summary": self.rounds_summary,
            "judge_decisions": self.judge_decisions,
            "field_evidence_summary": self.field_evidence_summary,
            "warnings": self.warnings,
            "connectors_failed": self.connectors_failed,
            "log": self.log,
        }
