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

"""Text analysis, civic unit routing, and deduplication API router."""

from fastapi import APIRouter, Depends, HTTPException

from app.core.config import MODEL_VERSION
from app.core.security import internal_caller
from app.schemas.analysis import AnalysisRequest, AnalysisResponse
from app.services.civic_classifier import classify_text
from app.services.deduplication import find_similar_reports
from app.services.model_loader import get_ai_engine

router = APIRouter(tags=["AI Inference"])


@router.post("/analyze", response_model=AnalysisResponse)
def analyze(body: AnalysisRequest, tenant: str = Depends(internal_caller)) -> AnalysisResponse:
    """Analyze civic incident text, predict municipal department and urgency, and detect duplicates."""
    labels = list(dict.fromkeys(body.labels))
    if len(labels) != len(body.labels) or any(example.label not in labels for example in body.examples):
        raise HTTPException(status_code=422, detail="Examples must use unique declared labels")

    ranked, signals = classify_text(body.text, labels, body.examples)
    model, _, _, _ = get_ai_engine()

    similar_matches = find_similar_reports(
        body.text,
        body.candidates,
        query_lat=body.latitude,
        query_lon=body.longitude,
        query_time=body.created_at,
    )

    return AnalysisResponse(
        model_version=MODEL_VERSION if model is not None else "multinomial-nb-bow-v1",
        ranked_labels=ranked,
        signals=signals,
        similar=similar_matches,
    )
