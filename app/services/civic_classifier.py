# SPDX-FileCopyrightText: 2026 HouHackathon-CHP
# SPDX-License-Identifier: Apache-2.0

"""Rank civic units and urgency levels against reference texts."""

import math

from app.core.config import MIN_REFERENCE_SIMILARITY
from app.schemas.analysis import Example


SOFTMAX_TEMPERATURE = 0.05


# Label meanings used by E5 when a tenant has little or no reviewed history.
LABEL_DESCRIPTIONS = {
    "infrastructure": "Hạ tầng kỹ thuật, tình trạng công trình, mặt đường, chiếu sáng và thoát nước.",
    "environment": "Môi trường đô thị, vệ sinh, chất thải, chất lượng nước, không khí và cây xanh.",
    "transport": "Giao thông, an toàn đi lại, va chạm, điều tiết phương tiện và vận tải công cộng.",
    "intake": "Tiếp nhận kiến nghị chung và thủ tục hành chính đô thị.",
    "high": "Nguy cơ tức thời đối với tính mạng, sức khỏe hoặc an toàn; cần can thiệp khẩn cấp.",
    "normal": "Sự cố đang ảnh hưởng đến sinh hoạt hoặc dịch vụ, cần xử lý theo quy trình thường xuyên.",
    "low": "Góp ý cải thiện về lâu dài, có thể lên kế hoạch, ít ảnh hưởng hiện tại.",
}


def references(labels: list[str], examples: list[Example]) -> list[Example]:
    return [Example(label=label, text=LABEL_DESCRIPTIONS[label])
            for label in labels if label in LABEL_DESCRIPTIONS] + examples


def classify_text(
    labels: list[str], examples: list[Example], similarities: list[float]
) -> tuple[list[dict], list[str]]:
    """Rank each label by the closest reference text in the neural embedding space."""
    by_label = {label: 0.0 for label in labels}
    best_example = None
    best_score = MIN_REFERENCE_SIMILARITY
    for example, score in zip(examples, similarities, strict=True):
        by_label[example.label] = max(by_label[example.label], score)
        if score >= best_score:
            best_example, best_score = example, score

    if best_example is None:
        return [{"label": label, "score": round(1.0 / len(labels), 4)} for label in labels], []

    weights = {label: math.exp((score - best_score) / SOFTMAX_TEMPERATURE)
               for label, score in by_label.items()}
    total = sum(weights.values())
    ordered = sorted(labels, key=lambda label: (-weights[label], label))
    ranked = [{"label": label, "score": round(weights[label] / total, 4)} for label in ordered]
    if ranked[0]["score"] == ranked[1]["score"]:
        return ranked, []
    signal = " ".join(best_example.text.split())[:140]
    return ranked, [signal]
