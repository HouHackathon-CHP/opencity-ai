# SPDX-FileCopyrightText: 2026 HouHackathon-CHP
# SPDX-License-Identifier: Apache-2.0

"""Configuration settings for OpenCity AI Microservice."""

import os

INTERNAL_SECRET = os.getenv("INTERNAL_GATEWAY_SECRET", "")


def score_setting(name: str, default: float) -> float:
    value = float(os.getenv(name, default))
    if not 0 <= value <= 1:
        raise ValueError(f"{name} must be between 0 and 1")
    return value


MIN_REFERENCE_SIMILARITY = score_setting("AI_MIN_REFERENCE_SIMILARITY", 0.78)
MIN_DUPLICATE_COSINE = score_setting("AI_MIN_DUPLICATE_COSINE", 0.89)
MIN_DUPLICATE_SCORE = score_setting("AI_MIN_DUPLICATE_SCORE", 0.35)
