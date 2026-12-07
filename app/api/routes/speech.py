# SPDX-FileCopyrightText: 2026 HouHackathon-CHP
# SPDX-License-Identifier: Apache-2.0
"""Internal Vietnamese speech synthesis for OpenCity receipts."""

import subprocess

from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel, Field

from app.core.security import internal_caller
from app.receipt_tts.synthesis import load_readback


router = APIRouter(tags=["Voice AI"], dependencies=[Depends(internal_caller)])


class SpeechRequest(BaseModel):
    text: str = Field(min_length=1, max_length=120)


@router.post("/synthesize", response_class=Response, responses={200: {"content": {"audio/wav": {}}}})
def synthesize_speech(body: SpeechRequest) -> Response:
    engine = load_readback()
    if engine is None:
        raise HTTPException(status_code=503, detail="Vietnamese speech synthesis is disabled")
    try:
        result = engine.synthesize(body.text)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (OSError, subprocess.SubprocessError) as exc:
        raise HTTPException(status_code=503, detail="Vietnamese speech synthesis is unavailable") from exc
    return Response(result, media_type="audio/wav")
