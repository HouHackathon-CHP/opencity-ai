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

"""Speech-to-Text Voice Transcription API Route."""

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile

from app.core.security import internal_caller
from app.schemas.analysis import VoiceTranscriptionResponse
from app.services.voice_transcriber import transcribe_audio

router = APIRouter(tags=["Voice AI"])

MAX_AUDIO_BYTES = 25 * 1024 * 104  # 25 MiB


@router.post("/transcribe", response_model=VoiceTranscriptionResponse)
@router.post("/api/opencity/reports/voice-transcribe", response_model=VoiceTranscriptionResponse)
async def transcribe_speech(
    audio: UploadFile = File(..., description="Audio recording file (WebM, WAV, MP3, OGG, M4A)"),
) -> VoiceTranscriptionResponse:
    """Transcribe spoken citizen report, generate title, and predict civic category & urgency."""
    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Empty audio file received.")
    if len(audio_bytes) > MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail="Audio file exceeds 25 MiB limit.")

    try:
        result = transcribe_audio(audio_bytes)
        return VoiceTranscriptionResponse(**result)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Speech transcription failed: {exc}")
