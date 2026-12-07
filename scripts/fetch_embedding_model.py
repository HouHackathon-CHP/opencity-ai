# SPDX-FileCopyrightText: 2026 HouHackathon-CHP
# SPDX-License-Identifier: Apache-2.0
"""Install the reviewed E5 embedding model into a runtime cache and verify each file."""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

from app.core.model_assets import MODEL_DIR, MODEL_FILES, MODEL_NAME, MODEL_REVISION, model_checksum


def install_model_files(
    model_name: str,
    revision: str,
    model_dir: Path,
    files: dict[str, str],
    remote_prefix: str = "",
) -> None:
    """Download pinned Hugging Face assets and verify SHA-256 checksums."""
    for rel_path, checksum in files.items():
        target = model_dir / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_file() and model_checksum(target) == checksum:
            print(f"Verified {rel_path}.")
            continue
        url = f"https://huggingface.co/{model_name}/resolve/{revision}/{remote_prefix}{rel_path}"
        print(f"Downloading {rel_path} from {model_name}@{revision[:7]}…", flush=True)
        with TemporaryDirectory(dir=target.parent) as directory:
            temporary = Path(directory) / target.name
            request = Request(url, headers={"User-Agent": "OpenCity-model-download/1.0"})
            digest = hashlib.sha256()
            with urlopen(request, timeout=180) as response, temporary.open("wb") as output:
                for chunk in iter(lambda: response.read(1024 * 1024), b""):
                    digest.update(chunk)
                    output.write(chunk)
            if digest.hexdigest() != checksum:
                raise SystemExit(f"Checksum mismatch for {rel_path}")
            temporary.replace(target)
        print(f"Verified {rel_path}.")


def main() -> None:
    install_model_files(MODEL_NAME, MODEL_REVISION, MODEL_DIR, MODEL_FILES, remote_prefix="onnx/")


if __name__ == "__main__":
    main()
