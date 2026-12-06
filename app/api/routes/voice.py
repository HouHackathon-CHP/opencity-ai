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
