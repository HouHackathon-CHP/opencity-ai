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

"""Internal inference service for OpenCity."""

from contextlib import asynccontextmanager
from fastapi import FastAPI

from app.api.routes import analyze_router, health_router, voice_router
from app.api.routes.speech import router as speech_router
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
