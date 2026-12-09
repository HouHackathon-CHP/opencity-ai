# SPDX-FileCopyrightText: 2026 HouHackathon-CHP
# SPDX-License-Identifier: Apache-2.0

"""Text analysis, civic unit routing, and deduplication API router."""

from fastapi import APIRouter, Depends, HTTPException

from app.core.model_assets import MODEL_VERSION
from app.core.security import internal_caller
from app.schemas.analysis import AnalysisRequest, AnalysisResponse
from app.services.civic_classifier import classify_text, references
from app.services.deduplication import find_similar_reports
from app.services.embeddings import TextEncoder, get_encoder

router = APIRouter(tags=["AI Inference"])


@router.post("/analyze", response_model=AnalysisResponse)
def analyze(
    body: AnalysisRequest,
    tenant: str = Depends(internal_caller),
    encoder: TextEncoder = Depends(get_encoder),
) -> AnalysisResponse:
    """Analyze civic incident text, predict municipal department and urgency, and detect duplicates."""
    labels = list(dict.fromkeys(body.labels))
    if len(labels) != len(body.labels) or any(example.label not in labels for example in body.examples):
        raise HTTPException(status_code=422, detail="Examples must use unique declared labels")

    examples = references(labels, body.examples)
    if not examples:
        raise HTTPException(status_code=422, detail="Provide references for custom labels")

    scores = encoder.similarities(
        body.text,
        [example.text for example in examples] + [candidate.text for candidate in body.candidates],
    )
    example_count = len(examples)
    ranked, signals = classify_text(labels, examples, scores[:example_count])
    similar_matches = find_similar_reports(
        body.candidates,
        scores[example_count:],
        query_lat=body.latitude,
        query_lon=body.longitude,
        query_time=body.created_at,
    )

    return AnalysisResponse(
        model_version=MODEL_VERSION,
        ranked_labels=ranked,
        signals=signals,
        similar=similar_matches,
    )
