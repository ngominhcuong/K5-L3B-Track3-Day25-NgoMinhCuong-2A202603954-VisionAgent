"""Bước 6 — Visual overlay: Gold box (xanh lá) + Predicted box (đỏ)."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

GOLD_COLOR = (0, 200, 0)
PRED_COLOR = (230, 0, 0)


def norm1000_to_pixels(box, img_w: int, img_h: int) -> list[int]:
    """[xmin, ymin, xmax, ymax] 0–1000 -> pixel của ảnh kích thước (img_w, img_h)."""
    x1, y1, x2, y2 = box
    return [round(x1 * img_w / 1000), round(y1 * img_h / 1000),
            round(x2 * img_w / 1000), round(y2 * img_h / 1000)]


def draw_overlay(image_path, gold_box, pred_box, out_path, caption: str = "") -> Path:
    """Vẽ gold (xanh lá) và pred (đỏ) lên ảnh gốc, lưu PNG vào out_path.

    - gold_box / pred_box: box 0–1000 hoặc None (bỏ qua box None).
    - Độ dày nét tỉ lệ với kích thước ảnh (≥ 3 px), có nhãn "GOLD"/"PRED".
    - caption (tuỳ chọn) in ở góc trên trái trên nền đen.
    """
    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    draw = ImageDraw.Draw(image)
    width = max(3, round(min(image.size) / 200))
    overlays = (("GOLD", gold_box, GOLD_COLOR), ("PRED", pred_box, PRED_COLOR))
    for label, box, color in overlays:
        if box is not None:
            draw.rectangle(norm1000_to_pixels(box, *image.size), outline=color, width=width)
    font = ImageFont.load_default()
    lines = [(label, color) for label, box, color in overlays if box is not None]
    if caption:
        lines.insert(0, (caption, "white"))
    for index, (label, color) in enumerate(lines):
        x, y = 5, 5 + 17 * index
        draw.rectangle((x - 2, y - 1, x + int(draw.textlength(label, font=font)) + 2, y + 15), fill="black")
        draw.text((x, y), label, font=font, fill=color)
    destination = Path(out_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    image.save(destination, format="PNG")
    return destination
