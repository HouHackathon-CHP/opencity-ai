# SPDX-FileCopyrightText: 2026 HouHackathon-CHP
# SPDX-License-Identifier: Apache-2.0
"""Pinned upstream files used by the local text and speech models."""

import hashlib
import os
from pathlib import Path


MODEL_NAME = "intfloat/multilingual-e5-small"
MODEL_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
MODEL_VERSION = f"multilingual-e5-small-{MODEL_REVISION[:7]}-v1"
MODEL_DIR = Path(os.getenv("OPENCITY_MODEL_DIR", Path.home() / ".cache/opencity/e5-small"))
MODEL_FILES = {
    "model.onnx": "ca456c06b3a9505ddfd9131408916dd79290368331e7d76bb621f1cba6bc8665",
    "tokenizer.json": "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
}

VOICE_MODEL_NAME = "vinai/PhoWhisper-tiny"
VOICE_MODEL_REVISION = "cc51d32be916efebde04ff549854fa1741cb5c02"
VOICE_MODEL_VERSION = f"phowhisper-tiny-{VOICE_MODEL_REVISION[:7]}"
VOICE_MODEL_DIR = Path(os.getenv("OPENCITY_VOICE_MODEL_DIR", Path.home() / ".cache/opencity/phowhisper-tiny"))
VOICE_MODEL_FILES = {
    "pytorch_model.bin": "d2ce792bf53cf5854959034b66818cd59d65d356cf64f81bffab8791b7122714",
    "config.json": "61a12d4f8720d964d934a3b6419de2974c397e10754b94773dad7b27e91e9bd1",
    "generation_config.json": "5c4dc0383daf8ff747a59258ab43eb94f5449387b0c96829e1423c438d7e768a",
    "preprocessor_config.json": "a6a76d28c93edb273669eb9e0b0636a2bddbb1272c3261e47b7ca6dfdbac1b8d",
    "tokenizer.json": "c218b12acbc2168cad951ae8a8c8d345df09dfa63b787214d4ac27762170fd7b",
    "tokenizer_config.json": "14f84bdf4b9ecdbd4738ddc81c17a1baedfc02bb93c6e049c951e15a1b40b70d",
    "normalizer.json": "bf1c507dc8724ca9cf9903640dacfb69dae2f00edee4f21ceba106a7392f26dd",
    "special_tokens_map.json": "b0aac6950381c4ae2f60b3f0fab04bcfe399a6a320cb3e4c7aee2d52924d733e",
    "added_tokens.json": "ce949fe720c14311cb6c446e69cfe340dc669d7b006077a6feed6ae571dd7e88",
    "merges.txt": "78f27f801feb4283ae969d4cadacb28fc051b655647402b1a252c7079ea11c46",
    "vocab.json": "8f680bba319e01a653d2e8a5dbc17a9157179e0576e6ce74ce0c06356c6e24f9",
}


def model_checksum(path: Path) -> str:
    """Compute SHA-256 hex digest of a local model asset."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_model_files(directory: Path, files: dict[str, str]) -> Path:
    """Ensure all pinned assets exist under directory and match expected SHA-256 digests."""
    for rel_path, checksum in files.items():
        target = directory / rel_path
        if not target.is_file() or model_checksum(target) != checksum:
            raise ValueError(f"Missing or invalid checksum for {rel_path}")
    return directory
