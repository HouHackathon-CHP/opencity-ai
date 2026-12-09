# SPDX-FileCopyrightText: 2026 HouHackathon-CHP
# SPDX-License-Identifier: Apache-2.0

"""Generic classification works beyond civic categories and fails closed."""

import pytest
from fastapi.testclient import TestClient
from app.main import app
from app.core import security
from app.services.embeddings import get_encoder


class Encoder:
    def similarities(self, text, references):
        return [0.95, 0.1]


@pytest.fixture()
def api(monkeypatch):
    monkeypatch.setattr(security, "INTERNAL_SECRET", "test-secret")
    app.dependency_overrides[get_encoder] = lambda: Encoder()
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()


AUTH = {"X-Internal-Secret": "test-secret", "X-DXOS-Tenant": "tenant-a"}


@pytest.mark.parametrize("labels", [["inspection", "monitor"], ["leave_approved", "leave_rejected"], ["repair_now", "plan_repair"]])
def test_arbitrary_package_labels_use_the_same_capability(api, labels):
    response = api.post("/capabilities/classify", headers=AUTH, json={"text": "Đề nghị kiểm tra yêu cầu", "labels": labels,
        "examples": [{"label": labels[0], "text": "Cần kiểm tra yêu cầu này"}, {"label": labels[1], "text": "Theo dõi thêm thông tin"}]})
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["format"] == "dxos.ai.classification.v1" and result["advisory"]
    assert result["ranked_labels"][0]["label"] == labels[0]
    assert result["abstained"] is False


def test_untrusted_missing_context_and_invalid_references_are_rejected(api, monkeypatch):
    body = {"text": "Đề nghị kiểm tra", "labels": ["first", "second"],
            "examples": [{"label": "first", "text": "Example one"}, {"label": "second", "text": "Example two"}]}
    assert api.post("/capabilities/classify", json=body).status_code == 403
    assert api.post("/capabilities/classify", headers={"X-Internal-Secret": "test-secret"}, json=body).status_code == 403
    broken = {**body, "labels": ["first", "first"]}
    assert api.post("/capabilities/classify", headers=AUTH, json=broken).status_code == 422
    monkeypatch.setattr(security, "INTERNAL_SECRET", "")
    assert api.post("/capabilities/classify", headers=AUTH, json=body).status_code == 503


def test_no_reference_match_abstains(api):
    class Uncertain:
        def similarities(self, text, references):
            return [0.1, 0.2]
    app.dependency_overrides[get_encoder] = lambda: Uncertain()
    result = api.post("/capabilities/classify", headers=AUTH, json={"text": "Nội dung khác hoàn toàn", "labels": ["first", "second"],
        "examples": [{"label": "first", "text": "Example one"}, {"label": "second", "text": "Example two"}]}).json()
    assert result["abstained"] is True
