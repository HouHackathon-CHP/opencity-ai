# SPDX-FileCopyrightText: 2026 HouHackathon-CHP
# SPDX-License-Identifier: Apache-2.0

"""Configuration settings for OpenCity AI Microservice."""

import os

INTERNAL_SECRET = os.getenv("INTERNAL_GATEWAY_SECRET", "")
