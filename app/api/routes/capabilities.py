# SPDX-FileCopyrightText: 2026 HouHackathon-CHP
# SPDX-License-Identifier: Apache-2.0

"""Domain-independent E5 classification; labels and references belong to the caller."""

from typing import Annotated
import hmac
import os
from fastapi import APIRouter, Depends, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.core.model_assets import MODEL_VERSION
from app.core import security
from app.schemas.analysis import Example
from app.services.civic_classifier import classify_text
from app.services.embeddings import TextEncoder, get_encoder

router = APIRouter(tags=["Reusable AI capabilities"])


def capability_caller(x_internal_secret: str | None = Header(default=None), x_dxos_tenant: str | None = Header(default=None)):
    secret = os.getenv("INTELLIGENCE_PROVIDER_SECRET", "") or security.INTERNAL_SECRET
    if not secret:
        raise HTTPException(503, detail="Configure internal authentication before enabling reusable inference")
    if not x_internal_secret or not hmac.compare_digest(x_internal_secret, secret) or not x_dxos_tenant:
        raise HTTPException(403, detail="Tenant context required")
    return x_dxos_tenant


class ClassificationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=5, max_length=4000)
    labels: list[Annotated[str, Field(min_length=1, max_length=64)]] = Field(min_length=2, max_length=20)
    examples: list[Example] = Field(min_length=2, max_length=120)

    @model_validator(mode="after")
    def references(self):
        if len(set(self.labels)) != len(self.labels) or set(e.label for e in self.examples) != set(self.labels):
            raise ValueError("Each unique declared label requires a reference example")
        return self


@router.post("/capabilities/classify")
def classify(body: ClassificationRequest, tenant: str = Depends(capability_caller),
             encoder: TextEncoder = Depends(get_encoder)):
    scores = encoder.similarities(body.text, [example.text for example in body.examples])
    ranked, signals = classify_text(body.labels, body.examples, scores)
    return {"format": "dxos.ai.classification.v1", "advisory": True, "model_version": MODEL_VERSION,
            "ranked_labels": ranked, "abstained": not bool(signals)}
