# SPDX-License-Identifier: Apache-2.0
"""Health check API router."""

from fastapi import APIRouter, Depends

from app.core.model_assets import MODEL_NAME, MODEL_VERSION, VOICE_MODEL_NAME, VOICE_MODEL_VERSION
from app.schemas.analysis import HealthResponse
from app.services.embeddings import get_encoder
from app.services.voice_transcriber import get_voice_recognizer

router = APIRouter(tags=["Health"])


@router.get(
    "/health",
    response_model=HealthResponse,
    dependencies=[Depends(get_encoder), Depends(get_voice_recognizer)],
)
def health_check() -> HealthResponse:
    """Return readiness and the active verified text and voice models."""
    return HealthResponse(
        status="ok",
        service="opencity-ai",
        ai_model=MODEL_NAME,
        device="cpu",
        model_version=MODEL_VERSION,
        voice_model=VOICE_MODEL_NAME,
        voice_model_version=VOICE_MODEL_VERSION,
    )
