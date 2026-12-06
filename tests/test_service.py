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

"""Unit tests for OpenCity AI Microservice."""

import sys
from pathlib import Path

# Ensure app module is in python sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture
def client():
    return TestClient(app)


def test_health_check(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["service"] == "opencity-ai"
    assert data["ai_model"] == "intfloat/multilingual-e5-small"
    assert data["model_version"].startswith("multilingual-e5-small-")
    assert data["voice_model"] == "vinai/PhoWhisper-tiny"
    assert data["voice_model_version"].startswith("phowhisper-tiny-")


def test_analyze_civic_classification(client):
    payload = {
        "text": "Đèn tín hiệu giao thông ngã tư Chùa Bộc bị hỏng gây ùn tắc nghiêm trọng",
        "labels": ["transport", "infrastructure", "environment", "intake"],
        "examples": [
            {"label": "transport", "text": "Tắc đường kẹt xe"},
            {"label": "infrastructure", "text": "Hỏng cột điện vỡ cống"},
            {"label": "environment", "text": "Rác thải ô nhiễm cây gãy"},
            {"label": "intake", "text": "Thủ tục hành chính"},
        ],
        "candidates": [],
    }
    response = client.post("/analyze", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "ranked_labels" in data
    assert len(data["ranked_labels"]) == 4
    # The top ranked label should be transport
    top_label = data["ranked_labels"][0]["label"]
    assert top_label in ["transport", "infrastructure"]


def test_analyze_requires_internal_secret_when_configured(client, monkeypatch):
    from app.core import security

    monkeypatch.setattr(security, "INTERNAL_SECRET", "integration-secret")
    payload = {
        "text": "Cột điện hỏng cần sửa ngay",
        "labels": ["infrastructure", "environment"],
        "examples": [
            {"label": "infrastructure", "text": "Cột điện hỏng"},
            {"label": "environment", "text": "Rác thải tồn đọng"},
        ],
    }
    assert client.post("/analyze", json=payload).status_code == 403
    response = client.post("/analyze", json=payload,
                           headers={"X-Internal-Secret": "integration-secret",
                                    "X-DXOS-Tenant": "demo"})
    assert response.status_code == 200


def test_backend_triage_contract_accepts_location_and_urgency(client, monkeypatch):
    from app.core import security

    monkeypatch.setattr(security, "INTERNAL_SECRET", "integration-secret")
    headers = {"X-Internal-Secret": "integration-secret", "X-DXOS-Tenant": "demo"}
    unit_response = client.post("/analyze", headers=headers, json={
        "text": "Cây đổ chắn đường trước trường học",
        "labels": ["environment", "infrastructure", "intake", "transport"],
        "examples": [
            {"label": "environment", "text": "Cây xanh gãy đổ nguy hiểm"},
            {"label": "transport", "text": "Xe buýt chậm tuyến đường"},
        ],
        "candidates": [{
            "id": "report-2", "text": "Cây đổ trên phố gần trường học",
            "latitude": 21.028, "longitude": 105.854,
            "created_at": "2026-11-25T08:00:00+07:00",
        }],
        "latitude": 21.0281, "longitude": 105.8541,
        "created_at": "2026-11-25T08:15:00+07:00",
    })
    assert unit_response.status_code == 200
    result = unit_response.json()
    assert result["ranked_labels"][0]["label"] in {"environment", "infrastructure", "intake", "transport"}
    assert "model_version" in result and "similar" in result and "signals" in result

    urgency_response = client.post("/analyze", headers=headers, json={
        "text": "Cây đổ chắn đường trước trường học",
        "labels": ["high", "normal", "low"],
        "examples": [
            {"label": "high", "text": "Cây đổ chắn đường nguy hiểm"},
            {"label": "normal", "text": "Đèn đường hỏng cần sửa"},
            {"label": "low", "text": "Đề xuất trồng thêm cây xanh"},
        ],
    })
    assert urgency_response.status_code == 200
    assert urgency_response.json()["ranked_labels"][0]["label"] in {"high", "normal", "low"}


def test_analyze_spatiotemporal_deduplication(client):
    payload = {
        "text": "Cây xà cừ cổ thụ bật gốc chắn ngang đường Chùa Bộc",
        "labels": ["transport", "infrastructure", "environment", "intake"],
        "examples": [
            {"label": "environment", "text": "Cây đổ gãy cành"},
            {"label": "transport", "text": "Tắc nghẽn giao thông"},
        ],
        "candidates": [
            {
                "id": "rep_nearby_same_time",
                "text": "Cây to đổ chắn lối đi phố Chùa Bộc",
                "latitude": 21.0080,
                "longitude": 105.8285,
                "created_at": "2026-11-14T08:00:00Z",
            },
            {
                "id": "rep_far_away",
                "text": "Ngập nước tại quận Cầu Giấy",
                "latitude": 21.0360,
                "longitude": 105.7900,
                "created_at": "2026-11-14T08:00:00Z",
            },
            {
                "id": "rep_unrelated_nearby",
                "text": "Tuyến xe buýt Chùa Bộc đổi lộ trình",
                "latitude": 21.0082,
                "longitude": 105.8286,
                "created_at": "2026-11-14T08:15:00Z",
            },
        ],
        "latitude": 21.0082,
        "longitude": 105.8286,
        "created_at": "2026-11-14T08:15:00Z",
    }
    response = client.post("/analyze", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "similar" in data
    assert len(data["similar"]) > 0
    # Nearby incident should have high similarity score
    assert data["similar"][0]["id"] == "rep_nearby_same_time"
    assert data["similar"][0]["similarity"] >= 0.5
    assert [match["id"] for match in data["similar"]] == ["rep_nearby_same_time"]


def _make_wav_bytes(freq_hz: float = 440.0, channels: int = 1, framerate: int = 16000) -> bytes:
    import io
    import wave
    import numpy as np

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(framerate)
        t = np.linspace(0, 1, framerate, endpoint=False)
        tone = (np.sin(2 * np.pi * freq_hz * t) * 10000).astype(np.int16)
        if channels > 1:
            tone = np.repeat(tone[:, None], channels, axis=1).reshape(-1)
        wf.writeframes(tone.tobytes())
    return buf.getvalue()


@pytest.mark.parametrize("path", ["/transcribe", "/api/opencity/reports/voice-transcribe"])
def test_voice_transcription_with_verified_phowhisper(client, path):
    wav_bytes = _make_wav_bytes(channels=2, framerate=44100)
    response = client.post(path, files={"audio": ("test.wav", wav_bytes, "audio/wav")})
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data["text"], str) and len(data["text"]) > 0
    assert data["suggested_category"] in {"Giao thông", "Hạ tầng", "Môi trường", "Khác"}
    assert data["suggested_unit"] in {"transport", "infrastructure", "environment", "intake"}
    assert data["urgency"] in {"high", "normal", "low"}
    assert data["duration_seconds"] == pytest.approx(1.0, abs=0.05)
    assert data["model_version"].startswith("phowhisper-tiny-")


def test_voice_rejects_invalid_audio_and_unauthenticated_calls(client, monkeypatch):
    from app.core import security

    assert client.post("/transcribe", files={"audio": ("clip.webm", b"webm-data", "audio/webm")}).status_code == 415
    assert client.post("/transcribe", files={"audio": ("empty.wav", b"", "audio/wav")}).status_code == 400

    monkeypatch.setattr(security, "INTERNAL_SECRET", "voice-secret")
    wav_bytes = _make_wav_bytes()
    assert client.post("/transcribe", files={"audio": ("test.wav", wav_bytes, "audio/wav")}).status_code == 403


def test_voice_rejects_truncated_wav(client):
    wav_bytes = _make_wav_bytes(channels=2)[:-1]
    response = client.post("/transcribe", files={"audio": ("truncated.wav", wav_bytes, "audio/wav")})
    assert response.status_code == 422


def test_health_reports_when_weights_are_missing(client, monkeypatch, tmp_path):
    from app.services import embeddings, voice_transcriber

    embeddings.load_encoder.cache_clear()
    monkeypatch.setattr(embeddings, "MODEL_DIR", tmp_path)
    assert client.get("/health").status_code == 503
    embeddings.load_encoder.cache_clear()

    voice_transcriber.load_voice_recognizer.cache_clear()
    monkeypatch.setattr(voice_transcriber, "VOICE_MODEL_DIR", tmp_path)
    assert client.get("/health").status_code == 503
    voice_transcriber.load_voice_recognizer.cache_clear()

