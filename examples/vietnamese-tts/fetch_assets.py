# SPDX-FileCopyrightText: 2026 HouHackathon-CHP
# SPDX-License-Identifier: Apache-2.0
"""Command-line entry point for fetching the verified demo assets."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from app.receipt_tts.assets import main

if __name__ == "__main__":
    main()
