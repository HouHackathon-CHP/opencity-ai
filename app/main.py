# SPDX-License-Identifier: Apache-2.0
"""Internal text analysis service for OpenCity."""

from fastapi import FastAPI

from app.api.routes import analyze_router, health_router, voice_router


app = FastAPI(title="OpenCity AI", version="2.0.0")
app.include_router(analyze_router)
app.include_router(health_router)
app.include_router(voice_router)
