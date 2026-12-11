"""converter.py — quy đổi box thô của model về chuẩn DUY NHẤT của Lab 25:
[xmin, ymin, xmax, ymax] trong hệ 0–1000.

Điền 2 hằng số theo KẾT QUẢ convention_probe.json (đừng đoán!), rồi hoàn thiện to_standard_box.
Script chấm của TA import file này và kiểm tra nó khớp với convention_probe.json.
"""

# Kết quả thăm dò trên Qwen3-VL-4B (xem convention_probe.json -> inferred_scale / inferred_order)
INFERRED_SCALE = None  # TODO: "norm1000" | "relative01" | "absolute_pixels"
INFERRED_ORDER = None  # TODO: "xyxy" | "yxyx"


def to_standard_box(raw_box, img_w, img_h):
    """raw_box (4 số theo quy ước của model) -> [xmin, ymin, xmax, ymax] 0–1000 (float).

    - Đổi thứ tự trục theo INFERRED_ORDER, đổi thang đo theo INFERRED_SCALE
      (absolute_pixels: chia cho img_w / img_h rồi × 1000).
    - Sắp xếp lại để xmin <= xmax, ymin <= ymax; clip vào [0, 1000].
    """
    if INFERRED_SCALE is None or INFERRED_ORDER is None:
        raise ValueError(
            "INFERRED_SCALE và INFERRED_ORDER chưa được điền — chạy `run_lab.py probe` rồi điền theo convention_probe.json"
        )
    if raw_box is None or len(raw_box) != 4:
        raise ValueError(f"raw_box phải gồm đúng 4 số, nhận được: {raw_box!r}")

    a, b, c, d = map(float, raw_box)

    if INFERRED_ORDER == "xyxy":
        x1, y1, x2, y2 = a, b, c, d
    elif INFERRED_ORDER == "yxyx":
        y1, x1, y2, x2 = a, b, c, d
    else:
        raise ValueError(f"INFERRED_ORDER không hợp lệ: {INFERRED_ORDER!r}")

    if INFERRED_SCALE == "norm1000":
        pass
    elif INFERRED_SCALE == "relative01":
        x1, y1, x2, y2 = x1 * 1000.0, y1 * 1000.0, x2 * 1000.0, y2 * 1000.0
    elif INFERRED_SCALE == "absolute_pixels":
        if not img_w or not img_h:
            raise ValueError(f"img_w và img_h phải > 0, nhận được: ({img_w}, {img_h})")
        x1, x2 = (x1 / img_w) * 1000.0, (x2 / img_w) * 1000.0
        y1, y2 = (y1 / img_h) * 1000.0, (y2 / img_h) * 1000.0
    else:
        raise ValueError(f"INFERRED_SCALE không hợp lệ: {INFERRED_SCALE!r}")

    xmin, xmax = sorted((x1, x2))
    ymin, ymax = sorted((y1, y2))
    return [
        round(max(0.0, min(1000.0, xmin)), 1),
        round(max(0.0, min(1000.0, ymin)), 1),
        round(max(0.0, min(1000.0, xmax)), 1),
        round(max(0.0, min(1000.0, ymax)), 1),
    ]
