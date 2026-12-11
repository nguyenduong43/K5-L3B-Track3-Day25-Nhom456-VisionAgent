"""Bước 6 — Visual overlay: Gold box (xanh lá) + Predicted box (đỏ)."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

GOLD_COLOR = (0, 200, 0)
PRED_COLOR = (230, 0, 0)


def norm1000_to_pixels(box, img_w: int, img_h: int) -> list[int]:
    """[xmin, ymin, xmax, ymax] 0–1000 -> pixel của ảnh kích thước (img_w, img_h)."""
    x1, y1, x2, y2 = (float(v) for v in box)
    px1 = max(0, min(img_w, int(round(x1 * img_w / 1000.0))))
    py1 = max(0, min(img_h, int(round(y1 * img_h / 1000.0))))
    px2 = max(0, min(img_w, int(round(x2 * img_w / 1000.0))))
    py2 = max(0, min(img_h, int(round(y2 * img_h / 1000.0))))
    return [px1, py1, px2, py2]


def _load_font(size: int):
    for font_name in ("DejaVuSans-Bold.ttf", "arialbd.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(font_name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_overlay(image_path, gold_box, pred_box, out_path, caption: str = "") -> Path:
    """Vẽ gold (xanh lá) và pred (đỏ) lên ảnh gốc, lưu PNG vào out_path.

    - gold_box / pred_box: box 0–1000 hoặc None (bỏ qua box None).
    - Độ dày nét tỉ lệ với kích thước ảnh (≥ 3 px), có nhãn "GOLD"/"PRED".
    - caption (tuỳ chọn) in ở góc trên trái trên nền đen.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with Image.open(image_path) as raw_im:
        im = ImageOps.exif_transpose(raw_im).convert("RGB")

    img_w, img_h = im.size
    draw = ImageDraw.Draw(im)
    line_w = max(3, int(round(min(img_w, img_h) / 200)))
    font_size = max(14, int(round(min(img_w, img_h) / 40)))
    font = _load_font(font_size)
    pad = max(3, line_w)

    for box, color, label in ((gold_box, GOLD_COLOR, "GOLD"), (pred_box, PRED_COLOR, "PRED")):
        if not box or len(box) != 4:
            continue
        x1, y1, x2, y2 = norm1000_to_pixels(box, img_w, img_h)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=line_w)
        tb = draw.textbbox((0, 0), label, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        lx = max(0, min(img_w - tw - 2 * pad, x1))
        ly = y1 - th - 2 * pad if y1 - th - 2 * pad >= 0 else min(img_h - th - 2 * pad, y1 + line_w)
        draw.rectangle([lx, ly, lx + tw + 2 * pad, ly + th + 2 * pad], fill=color)
        draw.text((lx + pad - tb[0], ly + pad - tb[1]), label, fill=(255, 255, 255), font=font)

    if caption:
        tb = draw.textbbox((0, 0), caption, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        draw.rectangle([0, 0, tw + 2 * pad, th + 2 * pad], fill=(0, 0, 0))
        draw.text((pad - tb[0], pad - tb[1]), caption, fill=(255, 255, 255), font=font)

    im.save(out_path, format="PNG")
    return out_path
