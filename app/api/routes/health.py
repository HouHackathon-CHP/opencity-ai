# SPDX-FileCopyrightText: 2026 HouHackathon-CHP
# SPDX-License-Identifier: Apache-2.0

"""Health check API router."""

from fastapi import APIRouter, Depends

from app.core.inference_device import inference_device
from app.core.model_assets import MODEL_NAME, MODEL_VERSION, VOICE_MODEL_NAME, VOICE_MODEL_VERSION
from app.receipt_tts.assets import REVISION as TTS_REVISION
from app.receipt_tts.synthesis import load_readback
from app.schemas.analysis import HealthResponse
from app.services.embeddings import get_encoder
from app.services.voice_transcriber import get_voice_recognizer

router = APIRouter(tags=["Health"])


@router.get(
    "/health",
    response_model=HealthResponse,
    response_model_exclude_none=True,
    dependencies=[Depends(get_encoder), Depends(get_voice_recognizer)],
)
def health_check() -> HealthResponse:
    """Return readiness and the active verified text and voice models."""
    tts_ready = load_readback() is not None
    return HealthResponse(
        status="ok",
        service="opencity-ai",
        ai_model=MODEL_NAME,
        device=inference_device(),
        model_version=MODEL_VERSION,
        voice_model=VOICE_MODEL_NAME,
        voice_model_version=VOICE_MODEL_VERSION,
        tts_model="VieNeu-TTS-v3-Nano" if tts_ready else None,
        tts_model_version=TTS_REVISION if tts_ready else None,
    )
