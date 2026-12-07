# SPDX-FileCopyrightText: 2026 HouHackathon-CHP
# SPDX-License-Identifier: Apache-2.0
"""Fetch the preset-only VieNeu Nano assets into a user-supplied directory."""

import argparse
import hashlib
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen


REVISION = "aba295eb96a6fa6003ebe417cc1f2802a7adc1dc"
MODEL = f"https://huggingface.co/pnnbao-ump/VieNeu-TTS-v3-Nano/resolve/{REVISION}"
SDK = "https://raw.githubusercontent.com/pnnbao97/VieNeu-TTS/6c12b81a369ac61ef906f1c936b5c983f2603660"
MODEL_FILES = {
    "text_encoder.onnx": "204f02cccae1f16ccb2d3840f05721a37fe250b82cbd456337a0ccb49615e4bf",
    "duration_predictor.onnx": "20fd7fa60006d0a48ee82e0451b3f920d2052588c083c756cce669f3947c0a68",
    "vector_estimator.onnx": "c6c1d4398ca35d3ad1bd3f0459413d1b975d09e7f2f3a2b4493a7b92bbf6ce93",
    "codec_decoder.onnx": "b0ab15e7828a39d53679e25b1ba4ba415a61311307202a6323130b9e1cc3029d",
    "constants.npz": "7c011938effe41687a9af85107a31a040dfcf0fb3d0f048ec10f4fb65c1a8829",
    "config.json": "3762f1716fd8d7a1451ddf2e051c03b0a341e8adda4f1dbd0db0ae9777514e56",
    "README.md": "b384262645214848872036daae39265a268b86c4403f44d6ff4caddf5a183df1",
}
ASSETS = {name: (f"{MODEL}/{name}", digest) for name, digest in MODEL_FILES.items()}
ASSETS.update({
    "voices_v3_nano.json": (f"{SDK}/src/vieneu/assets/voices_v3_nano.json",
                            "d525177fe383da368a014926a0d6bb556e6e49145222222cdfae9f489078ea5e"),
    "LICENSE": (f"{SDK}/LICENSE", "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4"),
})


def matches_digest(path, expected):
    with path.open("rb") as data:
        return hashlib.file_digest(data, "sha256").hexdigest() == expected


def verify_assets(directory):
    for name, (_, digest) in ASSETS.items():
        if not matches_digest(directory / name, digest):
            raise ValueError(f"SHA-256 mismatch for {name}")


def fetch(directory, name, url, expected):
    dest = directory / name
    if dest.is_file() and matches_digest(dest, expected):
        return
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as output:
        partial = Path(output.name)
    try:
        with urlopen(url, timeout=120) as response, partial.open("wb") as output:
            shutil.copyfileobj(response, output)
        if not matches_digest(partial, expected):
            raise ValueError(f"SHA-256 mismatch for {name}")
        partial.replace(dest)
    finally:
        partial.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    directory.mkdir(parents=True, exist_ok=True)
    for name, (url, digest) in ASSETS.items():
        fetch(directory, name, url, digest)
    print(f"Verified VieNeu-TTS-v3-Nano {REVISION} in {directory}")


if __name__ == "__main__":
    main()
