# SPDX-FileCopyrightText: 2026 HouHackathon-CHP
# SPDX-License-Identifier: Apache-2.0

"""Rank civic units and urgency levels against reference texts."""

import math

from app.schemas.analysis import Example


MIN_REFERENCE_SIMILARITY = 0.78
SOFTMAX_TEMPERATURE = 0.05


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
    signal = " ".join(best_example.text.split())[:140]
    return ranked, [signal]
