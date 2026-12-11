"""converter.py — quy đổi box thô của model về chuẩn DUY NHẤT của Lab 25:
[xmin, ymin, xmax, ymax] trong hệ 0–1000.

Điền 2 hằng số theo KẾT QUẢ convention_probe.json (đừng đoán!), rồi hoàn thiện to_standard_box.
Script chấm của TA import file này và kiểm tra nó khớp với convention_probe.json.
"""

# Quy ước đo từ Qwen3-VL-4B trên ba ảnh probe (convention_probe.json).
INFERRED_SCALE = "norm1000"
INFERRED_ORDER = "xyxy"


def to_standard_box(raw_box, img_w, img_h):
    """raw_box (4 số theo quy ước của model) -> [xmin, ymin, xmax, ymax] 0–1000 (float).

    - Đổi thứ tự trục theo INFERRED_ORDER, đổi thang đo theo INFERRED_SCALE
      (absolute_pixels: chia cho img_w / img_h rồi × 1000).
    - Sắp xếp lại để xmin <= xmax, ymin <= ymax; clip vào [0, 1000].
    """
    if INFERRED_ORDER == "xyxy":
        x1, y1, x2, y2 = raw_box
    elif INFERRED_ORDER == "yxyx":
        y1, x1, y2, x2 = raw_box
    else:
        raise ValueError(f"Unsupported coordinate order: {INFERRED_ORDER}")
    if INFERRED_SCALE == "relative01":
        x1, y1, x2, y2 = x1 * 1000, y1 * 1000, x2 * 1000, y2 * 1000
    elif INFERRED_SCALE == "absolute_pixels":
        if img_w <= 0 or img_h <= 0:
            raise ValueError("Image dimensions must be positive")
        x1, x2 = x1 * 1000 / img_w, x2 * 1000 / img_w
        y1, y2 = y1 * 1000 / img_h, y2 * 1000 / img_h
    elif INFERRED_SCALE != "norm1000":
        raise ValueError(f"Unsupported coordinate scale: {INFERRED_SCALE}")
    return [
        round(max(0.0, min(value, 1000.0)), 1)
        for value in (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
    ]
