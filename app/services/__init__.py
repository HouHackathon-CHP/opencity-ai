# SPDX-FileCopyrightText: 2026 HouHackathon-CHP
# SPDX-License-Identifier: Apache-2.0

"""AI Services module."""

from app.services.civic_classifier import classify_text
from app.services.deduplication import find_similar_reports
__all__ = ["classify_text", "find_similar_reports"]
