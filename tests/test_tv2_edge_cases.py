"""Edge-case unit tests cho phần việc Thành viên 2 (geometry, probe, converter)."""
from __future__ import annotations

import math

import pytest


def _valid_pred(**overrides):
    pred = {
        "image_id": "dmg_01",
        "category": "damage",
        "decision": "APPROVE",
        "abstain": False,
        "abstain_reason": None,
        "box_norm1000": [100, 100, 400, 400],
        "rationale": "visible dent",
        "latency_ms": 1200,
        "model_name": "Qwen/Qwen3-VL-4B-Instruct",
    }
    pred.update(overrides)
    return pred


def test_box_errors_edge_cases():
    from lab25.geometry import box_errors

    # Non-finite values and bools
    assert box_errors([float("nan"), 0, 500, 500])
    assert box_errors([0, float("inf"), 500, 500])
    assert box_errors([0, 0, False, 500])
    # Out of bounds
    assert box_errors([-1, 0, 500, 500])
    assert box_errors([0, 500, 500, 500])  # ymin == ymax
    # Exact area boundaries are exclusive: 0.002 < area_ratio < 0.90
    # 0.002 * 1_000_000 = 2000 -> 40 x 50 = 2000
    assert box_errors([0, 0, 40, 50])
    # 0.90 * 1_000_000 = 900_000 -> 900 x 1000 = 900_000
    assert box_errors([0, 0, 900, 1000])
    # Non-sequence
    assert box_errors(None)
    assert box_errors("0,0,500,500")


def test_prediction_errors_edge_cases():
    from lab25.geometry import prediction_errors

    # latency_ms must be finite positive number and not bool
    assert prediction_errors(_valid_pred(latency_ms=True))
    assert prediction_errors(_valid_pred(latency_ms=float("nan")))
    assert prediction_errors(_valid_pred(latency_ms=-10))
    # abstain must be strict bool
    assert prediction_errors(_valid_pred(abstain=0))
    assert prediction_errors(_valid_pred(abstain=1, decision="ABSTAIN", abstain_reason="BLURRY", box_norm1000=None))
    # abstain == False with non-None abstain_reason or ABSTAIN decision
    assert prediction_errors(_valid_pred(abstain_reason="BLURRY"))
    assert prediction_errors(_valid_pred(decision="ABSTAIN"))
    # Empty required strings
    assert prediction_errors(_valid_pred(image_id=""))
    assert prediction_errors(_valid_pred(category="   "))
    assert prediction_errors(_valid_pred(model_name=""))


def test_wilson_ci_bounds():
    from lab25.geometry import wilson_ci

    for k, n in ((0, 0), (0, 1), (1, 1), (0, 3), (2, 3), (3, 3), (50, 100)):
        lo, hi = wilson_ci(k, n)
        assert 0.0 <= lo <= hi <= 1.0
        assert math.isfinite(lo) and math.isfinite(hi)
