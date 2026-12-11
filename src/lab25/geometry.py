"""Hình học box & thống kê. Hệ chuẩn duy nhất: [xmin, ymin, xmax, ymax] trong 0–1000."""
from __future__ import annotations

import math

from .constants import ABSTAIN_REASONS, BOX_AREA_MAX, BOX_AREA_MIN, DECISIONS


def iou(box_a, box_b) -> float:
    """IoU của 2 box [xmin, ymin, xmax, ymax] (cùng hệ toạ độ).

    - Trả 0.0 nếu một trong hai box là None / rỗng / suy biến (diện tích 0).
    - Kết quả nằm trong [0, 1].
    """
    if not box_a or not box_b:
        return 0.0
    if len(box_a) != 4 or len(box_b) != 4:
        return 0.0
    area_a, area_b = box_area_ratio(box_a), box_area_ratio(box_b)
    if not area_a or not area_b:
        return 0.0
    width = max(0, min(box_a[2], box_b[2]) - max(box_a[0], box_b[0]))
    height = max(0, min(box_a[3], box_b[3]) - max(box_a[1], box_b[1]))
    intersection = width * height / 1_000_000
    return intersection / (area_a + area_b - intersection)


def box_area_ratio(box) -> float:
    """Tỉ lệ diện tích box (0–1000) so với toàn ảnh."""
    x1, y1, x2, y2 = map(float, box)
    return max(0.0, x2 - x1) * max(0.0, y2 - y1) / 1_000_000.0


def box_errors(box) -> list[str]:
    """Danh sách lỗi của một box chuẩn 0–1000 (rỗng = hợp lệ).

    Quy tắc (theo đề, Bước 5 – quy tắc 2):
      * đúng 4 số (int/float, không phải bool, không NaN)
      * 0 <= xmin < xmax <= 1000 và 0 <= ymin < ymax <= 1000
      * BOX_AREA_MIN < area_ratio < BOX_AREA_MAX
    """
    if not isinstance(box, (tuple, list)) or len(box) != 4:
        return ["Expected four coordinates"]
    if any(type(value) not in (int, float) or not -math.inf < value < math.inf for value in box):
        return ["Coordinates must be finite numbers"]
    x1, y1, x2, y2 = box
    if not (0 <= x1 < x2 <= 1000 and 0 <= y1 < y2 <= 1000):
        return ["Coordinates are unordered or out of bounds"]
    if not BOX_AREA_MIN < box_area_ratio(box) < BOX_AREA_MAX:
        return ["Box area outside the allowed range"]
    return []


def prediction_errors(pred: dict) -> list[str]:
    """Kiểm tra schema + nhất quán abstain/box của 1 dòng prediction (rỗng = hợp lệ).

    Quy tắc 1: abstain == True  -> decision == "ABSTAIN", abstain_reason ∈ ABSTAIN_REASONS,
                                   box_norm1000 là None hoặc [].
    Quy tắc 2: abstain == False -> decision ∈ {APPROVE, REJECT}, abstain_reason là None,
                                   box_norm1000 hợp lệ theo box_errors().
    Cũng yêu cầu: image_id (str), category (str), latency_ms > 0, model_name (str).
    """
    errors = []
    for field in ("image_id", "category", "model_name"):
        if not isinstance(pred.get(field), str):
            errors.append(f"{field} must be a string")
    latency = pred.get("latency_ms")
    if type(latency) not in (int, float) or not 0 < latency < math.inf:
        errors.append("latency_ms must be positive and finite")
    abstain = pred.get("abstain")
    decision = pred.get("decision")
    reason = pred.get("abstain_reason")
    box = pred.get("box_norm1000")
    if abstain is True:
        if decision != "ABSTAIN" or not isinstance(reason, str) or reason not in ABSTAIN_REASONS:
            errors.append("ABSTAIN requires a valid reason")
        if box is not None and box != []:
            errors.append("ABSTAIN must have no box")
    elif abstain is False:
        if decision not in ("APPROVE", "REJECT") or reason is not None:
            errors.append("Expected APPROVE or REJECT without an abstention reason")
        errors.extend(box_errors(box))
    else:
        errors.append("abstain must be a boolean")
    return errors


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Khoảng tin cậy Wilson score cho tỉ lệ k/n. n == 0 -> (0.0, 1.0)."""
    if n == 0:
        return 0.0, 1.0
    proportion = k / n
    adjustment = z * z / n
    denominator = 1 + adjustment
    center = (proportion + adjustment / 2) / denominator
    margin = z * math.sqrt((proportion * (1 - proportion) + adjustment / 4) / n) / denominator
    return max(0.0, center - margin), min(1.0, center + margin)
