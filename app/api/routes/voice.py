# SPDX-FileCopyrightText: 2026 HouHackathon-CHP
# SPDX-License-Identifier: Apache-2.0

"""Speech-to-text transcription API router backed by verified PhoWhisper."""

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool

from app.core.security import internal_caller
from app.schemas.analysis import VoiceTranscribeResponse
from app.services.embeddings import TextEncoder, get_encoder
from app.services.voice_transcriber import VietnameseSpeechRecognizer, get_voice_recognizer, transcribe_audio

MAX_AUDIO_BYTES = 25 * 1024 * 1024

router = APIRouter(tags=["Voice AI"], dependencies=[Depends(internal_caller)])


@router.post("/transcribe", response_model=VoiceTranscribeResponse)
@router.post("/api/opencity/reports/voice-transcribe", response_model=VoiceTranscribeResponse, include_in_schema=False)
async def transcribe_speech(
    audio: UploadFile = File(..., description="PCM WAV recording of spoken civic report"),
    encoder: TextEncoder = Depends(get_encoder),
    recognizer: VietnameseSpeechRecognizer = Depends(get_voice_recognizer),
) -> VoiceTranscribeResponse:
    """Transcribe spoken Vietnamese report audio and infer routing suggestions."""
    audio_bytes = await audio.read(MAX_AUDIO_BYTES + 1)
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Tệp âm thanh trống.")
    if len(audio_bytes) > MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail="Dung lượng tệp âm thanh vượt quá 25 MiB.")
    return await run_in_threadpool(transcribe_audio, audio_bytes, encoder, recognizer)
