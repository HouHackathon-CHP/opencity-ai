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

"""Health check API router."""

from fastapi import APIRouter

from app.core.config import DEVICE, MODEL_VERSION
from app.schemas.analysis import HealthResponse
from app.services.model_loader import get_ai_engine

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    """Return health status, active AI model backbone, and compute device."""
    model, _, _, is_multitask = get_ai_engine()
    if model is not None:
        ai_status = "phobert-base-v2-multitask" if is_multitask else "phobert-base-v2-12labels"
    else:
        ai_status = "fallback-nb"

    return HealthResponse(
        status="ok",
        service="opencity-ai",
        ai_model=ai_status,
        device=DEVICE,
        model_version=MODEL_VERSION if model is not None else "multinomial-nb-bow-v1",
    )
