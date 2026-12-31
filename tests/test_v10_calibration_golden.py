"""Tests for v1.0 probability calibration, Golden Dataset v1 evaluation, and Gemini baseline."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from eval.baselines import gemini
from pte.calibration import (
    ALGORITHM_NAME,
    SCHEMA_VERSION,
    IsotonicCalibrator,
    apply_calibration_to_field,
    compute_ece,
)
from pte.models import ResolvedField

ROOT = Path(__file__).resolve().parents[1]
GOLDEN_V1 = ROOT / "eval" / "golden_v1.jsonl"
RUN_EVAL = ROOT / "eval" / "run_eval.py"


# ---------------------------------------------------------------------------
# 1. IsotonicCalibrator (PAVA) & ECE
# ---------------------------------------------------------------------------


def test_pava_monotonicity_and_tie_prepooling() -> None:
    # Includes ties at 0.4 and 0.8 and deliberate inversions (0.8 -> 0, 0.2 -> 1).
    confidences = [0.2, 0.4, 0.4, 0.4, 0.6, 0.8, 0.8, 0.9]
    outcomes = [1, 0, 1, 0, 1, 0, 0, 1]

    cal = IsotonicCalibrator().fit(confidences, outcomes, n_bins=10)

    assert cal.is_fitted
    assert cal.n_samples == len(confidences)
    assert len(cal.knots_x) == len(cal.knots_y)
    assert len(cal.knots_x) >= 1

    # knots_x must be strictly increasing even with duplicate input x values.
    for i in range(len(cal.knots_x) - 1):
        assert cal.knots_x[i] < cal.knots_x[i + 1]

    # knots_y must be non-decreasing and bounded to [0.0, 1.0].
    for i, y in enumerate(cal.knots_y):
        assert 0.0 <= y <= 1.0
        if i > 0:
            assert cal.knots_y[i - 1] <= y

    # Calibrated predictions must be non-decreasing w.r.t. input confidence.
    probe = [i / 20.0 for i in range(21)]
    preds = cal.calibrate_many(probe)
    for i in range(len(preds) - 1):
        assert preds[i] <= preds[i + 1] + 1e-12


def test_linear_interpolation_and_clipping() -> None:
    cal = IsotonicCalibrator().fit([0.2, 0.8], [0.2, 0.8])

    assert cal.knots_x == (0.2, 0.8)
    assert cal.knots_y == (0.2, 0.8)

    # Exact midpoint linear interpolation.
    assert cal.calibrate(0.5) == pytest.approx(0.5, abs=1e-9)
    assert cal.calibrate(0.35) == pytest.approx(0.35, abs=1e-9)

    # Clamping outside fitted domain and outside [0.0, 1.0].
    assert cal.calibrate(-1.5) == pytest.approx(0.2, abs=1e-9)
    assert cal.calibrate(0.0) == pytest.approx(0.2, abs=1e-9)
    assert cal.calibrate(1.0) == pytest.approx(0.8, abs=1e-9)
    assert cal.calibrate(2.5) == pytest.approx(0.8, abs=1e-9)

    # Unfitted calibrator still clamps inputs to [0.0, 1.0].
    unfitted = IsotonicCalibrator()
    assert not unfitted.is_fitted
    assert unfitted.calibrate(-0.3) == 0.0
    assert unfitted.calibrate(0.42) == pytest.approx(0.42)
    assert unfitted.calibrate(1.7) == 1.0


def test_compute_ece_perfect_overconfident_and_empty() -> None:
    # Perfectly calibrated deterministic binary outcomes.
    perfect = compute_ece([0.0, 0.0, 1.0, 1.0], [0, 0, 1, 1], n_bins=10)
    assert perfect.ece == pytest.approx(0.0)
    assert perfect.mce == pytest.approx(0.0)
    assert perfect.brier_score == pytest.approx(0.0)
    assert perfect.n_samples == 4

    # Overconfident predictions: high confidence but mostly wrong.
    overconf = compute_ece([0.9, 0.95, 0.92, 0.88], [0, 0, 0, 1], n_bins=10)
    assert overconf.ece > 0.5
    assert overconf.mce >= overconf.ece
    assert overconf.brier_score > 0.5
    assert overconf.n_samples == 4

    # Empty input produces 10 empty bins and zero metrics.
    empty = compute_ece([], [], n_bins=10)
    assert empty.n_samples == 0
    assert empty.ece == 0.0
    assert empty.mce == 0.0
    assert empty.brier_score == 0.0
    assert len(empty.bins) == 10
    assert all(b.count == 0 and b.avg_confidence == 0.0 and b.accuracy == 0.0 for b in empty.bins)


def test_calibrator_save_load_round_trip(tmp_path: Path) -> None:
    cal = IsotonicCalibrator().fit(
        [0.1, 0.25, 0.5, 0.6, 0.85, 0.95],
        [0, 0, 1, 0, 1, 1],
        n_bins=5,
    )
    out_file = tmp_path / "nested" / "cal.json"
    saved_path = cal.save(out_file)
    assert saved_path == out_file
    assert out_file.exists()

    raw = json.loads(out_file.read_text(encoding="utf-8"))
    expected_keys = {
        "schema_version",
        "algorithm",
        "fitted_at",
        "n_samples",
        "n_bins",
        "knots_x",
        "knots_y",
        "ece_before",
        "ece_after",
        "mce_before",
        "mce_after",
        "brier_before",
        "brier_after",
        "bins_before",
        "bins",
    }
    assert expected_keys.issubset(raw.keys())
    assert raw["schema_version"] == SCHEMA_VERSION
    assert raw["algorithm"] == ALGORITHM_NAME
    assert raw["n_samples"] == 6
    assert raw["n_bins"] == 5
    assert len(raw["bins_before"]) == 5
    assert len(raw["bins"]) == 5

    loaded = IsotonicCalibrator.load(out_file)
    assert loaded.is_fitted
    assert loaded.fitted_at == cal.fitted_at
    assert loaded.n_samples == cal.n_samples
    assert loaded.n_bins == cal.n_bins
    assert loaded.knots_x == cal.knots_x
    assert loaded.knots_y == cal.knots_y
    assert loaded.ece_before == pytest.approx(raw["ece_before"])
    assert loaded.ece_after == pytest.approx(raw["ece_after"])
    assert loaded.mce_before == pytest.approx(raw["mce_before"])
    assert loaded.mce_after == pytest.approx(raw["mce_after"])
    assert loaded.brier_before == pytest.approx(raw["brier_before"])
    assert loaded.brier_after == pytest.approx(raw["brier_after"])
    assert loaded.to_dict() == raw


def test_apply_calibration_to_field_guards() -> None:
    # Force low calibrated outputs (0.4) to verify schema guard on verified fields.
    cal = IsotonicCalibrator().fit([0.0, 1.0], [0.4, 0.4])

    verified = ResolvedField(
        key="weight_g",
        section="core",
        value=590.0,
        status="verified",
        confidence=0.96,
    )
    cal_verified = apply_calibration_to_field(verified, cal)
    assert cal_verified.status == "verified"
    assert cal_verified.confidence >= 0.85
    assert cal_verified.confidence == pytest.approx(0.85)

    unknown = ResolvedField(
        key="height_mm",
        section="core",
        value=None,
        status="unknown",
        confidence=0.0,
    )
    cal_unknown = apply_calibration_to_field(unknown, cal)
    assert cal_unknown.status == "unknown"
    assert cal_unknown.confidence == 0.0

    single = ResolvedField(
        key="noise_db",
        section="attributes",
        value=77.0,
        status="single_source",
        confidence=0.72,
    )
    cal_single = apply_calibration_to_field(single, cal)
    assert cal_single.status == "single_source"
    assert 0.0 <= cal_single.confidence <= 1.0
    assert cal_single.confidence == pytest.approx(0.4)


# ---------------------------------------------------------------------------
# 2. Golden Dataset v1 + run_eval.py
# ---------------------------------------------------------------------------


def test_golden_v1_eval_fit_and_apply_calibration(tmp_path: Path) -> None:
    assert GOLDEN_V1.exists()
    cal_path = tmp_path / "cal.json"
    report_path = tmp_path / "report.json"
    out_dir = tmp_path / "out_first"

    res1 = subprocess.run(
        [
            sys.executable,
            str(RUN_EVAL),
            "--golden",
            str(GOLDEN_V1),
            "--out",
            str(out_dir),
            "--cache",
            str(tmp_path / "cache"),
            "--fit-calibration",
            str(cal_path),
            "--report-json",
            str(report_path),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res1.returncode == 0, f"stderr:\n{res1.stderr}\nstdout:\n{res1.stdout}"
    assert "BLOCKING ACs: PASS" in res1.stdout
    assert cal_path.exists()
    assert report_path.exists()

    report = json.loads(report_path.read_text(encoding="utf-8"))
    tot = report["totals"]
    items_count = report["items"]

    assert items_count == 14
    assert report["blocking_pass"] is True

    entity_accuracy = tot["entity_ok"] / items_count
    precision_at_verified = tot["verified_correct"] / tot["verified_total"]
    fabrication_rate = tot["fabricated"] / tot["values_total"]
    forbidden_hits = tot["forbidden_hits"]
    expected_status_accuracy = tot["status_ok"] / tot["status_expected"]

    assert tot["verified_total"] > 0
    assert tot["values_total"] > 0
    assert tot["status_expected"] > 0
    assert entity_accuracy == 1.0
    assert precision_at_verified == 1.0
    assert fabrication_rate == 0.0
    assert forbidden_hits == 0
    assert expected_status_accuracy == 1.0

    # Second run applying fitted calibration JSON.
    out_dir_cal = tmp_path / "out_cal"
    report_cal_path = tmp_path / "report_cal.json"
    res2 = subprocess.run(
        [
            sys.executable,
            str(RUN_EVAL),
            "--golden",
            str(GOLDEN_V1),
            "--out",
            str(out_dir_cal),
            "--cache",
            str(tmp_path / "cache"),
            "--calibration",
            str(cal_path),
            "--report-json",
            str(report_cal_path),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res2.returncode == 0, f"stderr:\n{res2.stderr}\nstdout:\n{res2.stdout}"
    assert "BLOCKING ACs: PASS" in res2.stdout

    report_cal = json.loads(report_cal_path.read_text(encoding="utf-8"))
    assert report_cal["blocking_pass"] is True
    assert report_cal["items"] == 14

    emitted_docs = sorted(out_dir_cal.glob("*.json"))
    assert len(emitted_docs) == 14
    for doc_file in emitted_docs:
        doc = json.loads(doc_file.read_text(encoding="utf-8"))
        assert "identity" in doc and "core" in doc and "attributes" in doc
        for sec in ("core", "attributes"):
            for field in doc[sec].values():
                conf = field.get("confidence")
                if isinstance(conf, (int, float)):
                    assert 0.0 <= float(conf) <= 1.0


# ---------------------------------------------------------------------------
# 3. Gemini Baseline (mocked httpx.post)
# ---------------------------------------------------------------------------


def test_gemini_baseline_ask_and_jsonl_output(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    captured_calls: list[dict] = []

    def fake_post(url: str, *, headers: dict, json: dict, timeout: int, trust_env: bool):
        captured_calls.append(
            {
                "url": url,
                "headers": headers,
                "json": json,
                "timeout": timeout,
                "trust_env": trust_env,
            }
        )
        payload = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "text": (
                                    "```json\n"
                                    '{"core.weight_g": 590, "identity.mpn": "06019H3002", '
                                    '"_note": "ignored in fields"}\n'
                                    "```"
                                )
                            }
                        ]
                    }
                }
            ]
        }
        return SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: payload,
        )

    monkeypatch.setattr(gemini.httpx, "post", fake_post)
    monkeypatch.setenv("GEMINI_API_KEY", "test-secret-key")

    golden_file = tmp_path / "mini_golden.jsonl"
    out_file = tmp_path / "gemini.jsonl"
    golden_item = {
        "id": "demo-drill-1",
        "name": "Bosch GSR 12V-35 FC",
        "hints": {"category": "power_tool"},
    }
    golden_file.write_text(json.dumps(golden_item) + "\n", encoding="utf-8")

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gemini.py",
            "--golden",
            str(golden_file),
            "--out",
            str(out_file),
            "--model",
            "gemini-2.5-flash",
        ],
    )
    rc = gemini.main()
    assert rc == 0

    assert len(captured_calls) == 1
    req = captured_calls[0]
    assert "gemini-2.5-flash:generateContent" in req["url"]
    assert req["headers"]["x-goog-api-key"] == "test-secret-key"
    assert req["json"]["tools"] == [{"google_search": {}}]
    assert req["json"]["generationConfig"] == {"temperature": 0}
    assert req["json"]["contents"][0]["parts"][0]["text"].startswith("Product: Bosch GSR 12V-35 FC")

    lines = [line for line in out_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 1
    rec = json.loads(lines[0])
    assert rec["id"] == "demo-drill-1"
    assert rec["fields"] == {"core.weight_g": 590, "identity.mpn": "06019H3002"}
    assert rec["raw"] == {
        "core.weight_g": 590,
        "identity.mpn": "06019H3002",
        "_note": "ignored in fields",
    }
