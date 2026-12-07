# SPDX-FileCopyrightText: 2026 HouHackathon-CHP
# SPDX-License-Identifier: Apache-2.0
"""Command-line entry point for the Vietnamese receipt demo."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from app.receipt_tts.synthesis import main

if __name__ == "__main__":
    main()
