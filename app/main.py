# SPDX-FileCopyrightText: 2026 HouHackathon-CHP
# SPDX-License-Identifier: Apache-2.0

"""Internal inference service for OpenCity."""

from contextlib import asynccontextmanager
from fastapi import FastAPI

from app.api.routes import analyze_router, health_router, voice_router
from app.api.routes.speech import router as speech_router
from app.api.routes.capabilities import router as capabilities_router
from app.core.inference_device import inference_device
from app.receipt_tts.synthesis import load_readback
from app.services.embeddings import load_encoder
from app.services.voice_transcriber import load_voice_recognizer


@asynccontextmanager
async def lifespan(app: FastAPI):
    if inference_device() == "cuda":
        load_encoder().similarities("Đèn đường bị hỏng", ["Cần sửa đèn đường"])
        load_voice_recognizer()
        load_readback()
    yield


app = FastAPI(title="OpenCity AI", version="2.0.0", lifespan=lifespan)
app.include_router(analyze_router)
app.include_router(health_router)
app.include_router(voice_router)
app.include_router(speech_router)
app.include_router(capabilities_router)
