# SPDX-FileCopyrightText: 2026 HouHackathon-CHP
# SPDX-License-Identifier: Apache-2.0
"""Install the reviewed PhoWhisper model into a runtime cache and verify each file."""

from app.core.model_assets import VOICE_MODEL_DIR, VOICE_MODEL_FILES, VOICE_MODEL_NAME, VOICE_MODEL_REVISION
from scripts.fetch_embedding_model import install_model_files


def main() -> None:
    install_model_files(VOICE_MODEL_NAME, VOICE_MODEL_REVISION, VOICE_MODEL_DIR, VOICE_MODEL_FILES)


if __name__ == "__main__":
    main()
