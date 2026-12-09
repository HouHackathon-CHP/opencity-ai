# SPDX-FileCopyrightText: 2026 HouHackathon-CHP
# SPDX-License-Identifier: Apache-2.0
from app.schemas.analysis import AnalysisRequest, Example
from app.services.civic_classifier import classify_text, references


def test_cold_start_and_reviewed_reference():
    request = AnalysisRequest(text="Một phản ánh mới", labels=["high", "normal", "low"])
    reviewed = Example(label="high", text="Sự cố đã được cán bộ kiểm tra")
    examples = references(request.labels, [reviewed])
    assert [item.label for item in examples] == request.labels + ["high"]
    ranked, signals = classify_text(request.labels, examples, [0.6, 0.5, 0.4, 0.96])
    assert ranked[0]["label"] == "high" and signals == [reviewed.text]
    for scores in ([0.9, 0.9, 0.5, 0.6], [0.1] * 4):
        assert classify_text(request.labels, examples, scores)[1] == []
