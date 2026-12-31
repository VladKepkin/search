"""Zero-dependency probability calibration (ECE/MCE/Brier + Isotonic PAVA)."""
from __future__ import annotations

import json
from bisect import bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .models import ResolvedField

SCHEMA_VERSION = 1
ALGORITHM_NAME = "isotonic_pava"


def _clamp01(x: float) -> float:
    fx = float(x)
    if fx <= 0.0:
        return 0.0
    if fx >= 1.0:
        return 1.0
    return fx


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass(frozen=True)
class CalibrationBin:
    bin_start: float
    bin_end: float
    avg_confidence: float
    accuracy: float
    count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "bin_start": round(self.bin_start, 6),
            "bin_end": round(self.bin_end, 6),
            "avg_confidence": round(self.avg_confidence, 6),
            "accuracy": round(self.accuracy, 6),
            "count": int(self.count),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CalibrationBin:
        return cls(
            bin_start=float(data.get("bin_start", 0.0)),
            bin_end=float(data.get("bin_end", 0.0)),
            avg_confidence=float(data.get("avg_confidence", 0.0)),
            accuracy=float(data.get("accuracy", 0.0)),
            count=int(data.get("count", 0)),
        )


@dataclass(frozen=True)
class CalibrationReport:
    ece: float
    mce: float
    brier_score: float
    n_samples: int
    bins: tuple[CalibrationBin, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ece": round(self.ece, 6),
            "mce": round(self.mce, 6),
            "brier_score": round(self.brier_score, 6),
            "n_samples": int(self.n_samples),
            "bins": [b.to_dict() for b in self.bins],
        }


def compute_ece(
    confidences: Sequence[float],
    outcomes: Sequence[int | bool | float],
    n_bins: int = 10,
) -> CalibrationReport:
    """Compute equal-width reliability bins, ECE, MCE, and Brier score."""
    if len(confidences) != len(outcomes):
        raise ValueError(
            f"confidences and outcomes must have equal length ({len(confidences)} != {len(outcomes)})"
        )
    bins_count = max(1, int(n_bins))
    n = len(confidences)
    if n == 0:
        empty_bins = tuple(
            CalibrationBin(
                bin_start=i / bins_count,
                bin_end=(i + 1) / bins_count,
                avg_confidence=0.0,
                accuracy=0.0,
                count=0,
            )
            for i in range(bins_count)
        )
        return CalibrationReport(
            ece=0.0,
            mce=0.0,
            brier_score=0.0,
            n_samples=0,
            bins=empty_bins,
        )

    sum_conf = [0.0] * bins_count
    sum_out = [0.0] * bins_count
    counts = [0] * bins_count
    brier_sum = 0.0

    for raw_c, raw_y in zip(confidences, outcomes):
        c = _clamp01(raw_c)
        y = _clamp01(float(raw_y))
        idx = min(bins_count - 1, int(c * bins_count))
        sum_conf[idx] += c
        sum_out[idx] += y
        counts[idx] += 1
        diff = c - y
        brier_sum += diff * diff

    ece = 0.0
    mce = 0.0
    built_bins: list[CalibrationBin] = []
    for i in range(bins_count):
        cnt = counts[i]
        b_start = i / bins_count
        b_end = (i + 1) / bins_count
        if cnt > 0:
            avg_c = sum_conf[i] / cnt
            acc = sum_out[i] / cnt
            gap = abs(avg_c - acc)
            ece += (cnt / n) * gap
            if gap > mce:
                mce = gap
        else:
            avg_c = 0.0
            acc = 0.0
        built_bins.append(
            CalibrationBin(
                bin_start=b_start,
                bin_end=b_end,
                avg_confidence=avg_c,
                accuracy=acc,
                count=cnt,
            )
        )

    return CalibrationReport(
        ece=ece,
        mce=mce,
        brier_score=brier_sum / n,
        n_samples=n,
        bins=tuple(built_bins),
    )


class IsotonicCalibrator:
    """Monotonic confidence calibrator using tie-pooled O(N) PAVA."""

    def __init__(self) -> None:
        self.knots_x: tuple[float, ...] = ()
        self.knots_y: tuple[float, ...] = ()
        self.fitted_at: str = ""
        self.n_samples: int = 0
        self.n_bins: int = 10
        self.ece_before: float = 0.0
        self.ece_after: float = 0.0
        self.mce_before: float = 0.0
        self.mce_after: float = 0.0
        self.brier_before: float = 0.0
        self.brier_after: float = 0.0
        self.bins_before: tuple[CalibrationBin, ...] = ()
        self.bins: tuple[CalibrationBin, ...] = ()

    @property
    def is_fitted(self) -> bool:
        return bool(self.knots_x and self.knots_y and len(self.knots_x) == len(self.knots_y))

    def fit(
        self,
        confidences: Sequence[float],
        outcomes: Sequence[int | bool | float],
        *,
        n_bins: int = 10,
    ) -> IsotonicCalibrator:
        if len(confidences) != len(outcomes):
            raise ValueError(
                f"confidences and outcomes must have equal length ({len(confidences)} != {len(outcomes)})"
            )
        eff_bins = max(1, int(n_bins))
        self.n_bins = eff_bins
        self.n_samples = len(confidences)
        self.fitted_at = _now_iso()

        before = compute_ece(confidences, outcomes, n_bins=eff_bins)
        self.ece_before = before.ece
        self.mce_before = before.mce
        self.brier_before = before.brier_score
        self.bins_before = before.bins

        if not confidences:
            self.knots_x = ()
            self.knots_y = ()
            self.ece_after = 0.0
            self.mce_after = 0.0
            self.brier_after = 0.0
            self.bins = before.bins
            return self

        # Tie pre-pooling: aggregate identical clamped confidence values.
        pooled: dict[float, list[float]] = {}
        for raw_c, raw_y in zip(confidences, outcomes):
            x = _clamp01(raw_c)
            y = _clamp01(float(raw_y))
            entry = pooled.get(x)
            if entry is None:
                pooled[x] = [y, 1.0]
            else:
                entry[0] += y
                entry[1] += 1.0

        # Stack-based PAVA in O(M) where M is number of unique x values.
        # Each block: [x_min, x_max, sum_y, weight]
        blocks: list[list[float]] = []
        for x in sorted(pooled.keys()):
            sum_y, w = pooled[x]
            blocks.append([x, x, sum_y, w])
            while len(blocks) >= 2:
                prev = blocks[-2]
                curr = blocks[-1]
                prev_mean = prev[2] / prev[3]
                curr_mean = curr[2] / curr[3]
                if prev_mean > curr_mean:
                    prev[1] = curr[1]
                    prev[2] += curr[2]
                    prev[3] += curr[3]
                    blocks.pop()
                else:
                    break

        # Build strictly increasing knots_x and non-decreasing knots_y.
        kx: list[float] = []
        ky: list[float] = []
        for x_min, x_max, sum_y, w in blocks:
            y_bar = _clamp01(sum_y / w)
            if not kx or x_min > kx[-1]:
                kx.append(x_min)
                ky.append(y_bar)
            if x_max > x_min:
                kx.append(x_max)
                ky.append(y_bar)

        self.knots_x = tuple(kx)
        self.knots_y = tuple(ky)

        calibrated = self.calibrate_many(confidences)
        after = compute_ece(calibrated, outcomes, n_bins=eff_bins)
        self.ece_after = after.ece
        self.mce_after = after.mce
        self.brier_after = after.brier_score
        self.bins = after.bins
        return self

    def calibrate(self, conf: float) -> float:
        x = _clamp01(conf)
        if not self.is_fitted:
            return x
        kx = self.knots_x
        ky = self.knots_y
        if x <= kx[0]:
            return _clamp01(ky[0])
        if x >= kx[-1]:
            return _clamp01(ky[-1])
        idx = bisect_right(kx, x)
        x0 = kx[idx - 1]
        x1 = kx[idx]
        y0 = ky[idx - 1]
        y1 = ky[idx]
        if x1 <= x0:
            return _clamp01(y1)
        t = (x - x0) / (x1 - x0)
        return _clamp01(y0 + t * (y1 - y0))

    def calibrate_many(self, confidences: Sequence[float]) -> list[float]:
        return [self.calibrate(c) for c in confidences]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "algorithm": ALGORITHM_NAME,
            "fitted_at": self.fitted_at,
            "n_samples": int(self.n_samples),
            "n_bins": int(self.n_bins),
            "knots_x": [float(x) for x in self.knots_x],
            "knots_y": [float(y) for y in self.knots_y],
            "ece_before": round(self.ece_before, 6),
            "ece_after": round(self.ece_after, 6),
            "mce_before": round(self.mce_before, 6),
            "mce_after": round(self.mce_after, 6),
            "brier_before": round(self.brier_before, 6),
            "brier_after": round(self.brier_after, 6),
            "bins_before": [b.to_dict() for b in self.bins_before],
            "bins": [b.to_dict() for b in self.bins],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> IsotonicCalibrator:
        obj = cls()
        kx = data.get("knots_x") or ()
        ky = data.get("knots_y") or ()
        obj.knots_x = tuple(float(x) for x in kx)
        obj.knots_y = tuple(_clamp01(float(y)) for y in ky)
        obj.fitted_at = str(data.get("fitted_at") or "")
        obj.n_samples = int(data.get("n_samples", 0))
        obj.n_bins = max(1, int(data.get("n_bins", 10)))
        obj.ece_before = float(data.get("ece_before", 0.0))
        obj.ece_after = float(data.get("ece_after", 0.0))
        obj.mce_before = float(data.get("mce_before", 0.0))
        obj.mce_after = float(data.get("mce_after", 0.0))
        obj.brier_before = float(data.get("brier_before", 0.0))
        obj.brier_after = float(data.get("brier_after", 0.0))
        obj.bins_before = tuple(CalibrationBin.from_dict(b) for b in (data.get("bins_before") or ()))
        obj.bins = tuple(CalibrationBin.from_dict(b) for b in (data.get("bins") or ()))
        return obj

    def save(self, path: str | Path) -> Path:
        out_path = Path(path).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> IsotonicCalibrator:
        in_path = Path(path).expanduser()
        data = json.loads(in_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Expected JSON object in calibrator file: {in_path}")
        return cls.from_dict(data)


def apply_calibration_to_field(
    rf: ResolvedField,
    calibrator: IsotonicCalibrator | None,
) -> ResolvedField:
    """Apply isotonic calibration with status-preserving Schema Guard."""
    if calibrator is None or not calibrator.is_fitted or rf.status == "unknown":
        return rf
    cal = calibrator.calibrate(rf.confidence)
    if rf.status == "verified":
        new_conf = round(max(0.85, min(1.0, cal)), 3)
    else:
        new_conf = round(max(0.0, min(1.0, cal)), 3)
    return rf.model_copy(update={"confidence": new_conf})
