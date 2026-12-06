# Copyright 2026 HouHackathon-CHP
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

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
