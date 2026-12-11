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


def test_convert_with_edge_cases():
    from lab25.probe import convert_with

    # absolute_pixels + yxyx + inverted corners + out-of-bounds
    # y1=96, x1=64, y2=192, x2=192 on 640x480 -> [100.0, 200.0, 300.0, 400.0]
    assert convert_with([192, 192, 96, 64], 640, 480, "absolute_pixels", "yxyx") == pytest.approx(
        [100.0, 200.0, 300.0, 400.0]
    )
    assert convert_with([-50, -20, 700, 600], 640, 480, "absolute_pixels", "xyxy") == [
        0.0,
        0.0,
        1000.0,
        1000.0,
    ]


def test_infer_convention_all_missing_and_tiebreak():
    from lab25.probe import infer_convention

    # All raw_box None -> should not crash; tie-break picks norm1000/xyxy with mean_iou 0.0
    all_none = [
        {"raw_box": None, "gold_box_norm1000": [100, 100, 400, 400], "img_w": 640, "img_h": 480},
        {"raw_box": None, "gold_box_norm1000": [200, 200, 500, 500], "img_w": 640, "img_h": 480},
    ]
    res = infer_convention(all_none)
    assert (res["inferred_scale"], res["inferred_order"]) == ("norm1000", "xyxy")
    assert res["mean_iou"] == 0.0
    assert len(res["hypotheses"]) == 6

    # Symmetric box [100, 100, 500, 500] on 1000x1000 gives IoU=1.0 for norm1000/xyxy, norm1000/yxyx,
    # absolute_pixels/xyxy, absolute_pixels/yxyx -> tie-break MUST pick norm1000/xyxy
    sym = [
        {"raw_box": [100, 100, 500, 500], "gold_box_norm1000": [100, 100, 500, 500], "img_w": 1000, "img_h": 1000}
    ]
    res_sym = infer_convention(sym)
    assert (res_sym["inferred_scale"], res_sym["inferred_order"]) == ("norm1000", "xyxy")
    assert res_sym["mean_iou"] == pytest.approx(1.0)


def test_converter_generic_all_conventions_and_clean_dir(monkeypatch):
    import importlib.util
    import sys
    from pathlib import Path
    from lab25.probe import ORDERS, SCALES, convert_with

    root = Path(__file__).resolve().parent.parent
    conv_path = root / "submission" / "converter.py"

    prev = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec = importlib.util.spec_from_file_location("tv2_converter_test", conv_path)
        conv = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(conv)
    finally:
        sys.dont_write_bytecode = prev

    # Before probe fills constants, INFERRED_SCALE / INFERRED_ORDER are None -> raise ValueError
    if conv.INFERRED_SCALE is None or conv.INFERRED_ORDER is None:
        with pytest.raises(ValueError):
            conv.to_standard_box([100, 200, 300, 400], 640, 480)

    # Verify all 6 (scale, order) combinations match convert_with (including inverted & OOB)
    for scale in SCALES:
        for order in ORDERS:
            monkeypatch.setattr(conv, "INFERRED_SCALE", scale)
            monkeypatch.setattr(conv, "INFERRED_ORDER", order)
            samples = (
                [100, 200, 300, 400],
                [400, 300, 100, 200],
                [-10, 5, 1020, 995],
            )
            for raw in samples:
                scaled = [v / 1000.0 for v in raw] if scale == "relative01" else raw
                expected = convert_with(scaled, 640, 480, scale, order)
                assert conv.to_standard_box(scaled, 640, 480) == pytest.approx(expected, abs=0.1)

    assert not (root / "submission" / "__pycache__").exists()
