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

"""Pydantic schemas for AI analysis, classification, and deduplication."""

from pydantic import BaseModel, Field


class Example(BaseModel):
    """Reference example used by the text classifier."""
    label: str = Field(min_length=1, max_length=64)
    text: str = Field(min_length=3, max_length=2000)


class Candidate(BaseModel):
    """Candidate report for spatiotemporal deduplication."""
    id: str = Field(min_length=1, max_length=128)
    text: str = Field(min_length=3, max_length=2000)
    latitude: float | None = None
    longitude: float | None = None
    created_at: str | None = None


class AnalysisRequest(BaseModel):
    """Incoming request for civic unit triage and incident deduplication."""
    text: str = Field(min_length=5, max_length=4000)
    labels: list[str] = Field(min_length=2, max_length=20)
    examples: list[Example] = Field(min_length=2, max_length=120)
    candidates: list[Candidate] = Field(default_factory=list, max_length=150)
    latitude: float | None = None
    longitude: float | None = None
    created_at: str | None = None


class RankedLabel(BaseModel):
    label: str
    score: float


class SimilarMatch(BaseModel):
    id: str
    similarity: float


class AnalysisResponse(BaseModel):
    model_version: str
    ranked_labels: list[RankedLabel]
    signals: list[str]
    similar: list[SimilarMatch]


class VoiceTranscribeResponse(BaseModel):
    text: str
    suggested_title: str
    suggested_category: str
    suggested_unit: str
    urgency: str
    duration_seconds: float
    model_version: str


class HealthResponse(BaseModel):
    status: str
    service: str
    ai_model: str
    device: str
    model_version: str
    voice_model: str
    voice_model_version: str
    tts_model: str | None = None
    tts_model_version: str | None = None

