# Copyright 2026 HouHackathon-CHP
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Gate direct dependencies by reviewed version and OSI-approved license metadata."""

import argparse
import re
from importlib.metadata import distribution
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REVIEWED = {
    "fastapi": ("0.115.0", "MIT"),
    "uvicorn": ("0.32.0", "BSD-3-Clause"),
    "pydantic": ("2.9.2", "MIT"),
    "python-multipart": ("0.0.32", "Apache-2.0"),
    "onnxruntime": ("1.23.2", "MIT"),
    "tokenizers": ("0.22.2", "Apache-2.0"),
    "numpy": ("2.2.6", "BSD-3-Clause"),
    "torch": ("2.12.1+cpu", "BSD-3-Clause"),
    "transformers": ("5.12.1", "Apache-2.0"),
}
LICENSE_CLASSIFIERS = {
    "MIT": "License :: OSI Approved :: MIT License",
    "BSD-3-Clause": "License :: OSI Approved :: BSD License",
    "Apache-2.0": "License :: OSI Approved :: Apache Software License",
}
LICENSE_METADATA_ALIASES = {"Apache-2.0": "Apache 2.0 License"}
CPU_WHEEL_SOURCE = "--find-links https://download.pytorch.org/whl/cpu/torch/"
GPU_WHEEL_SOURCE = "--extra-index-url https://download.pytorch.org/whl/cu130"
GPU_REVIEWED = {
    "torch": ("2.12.1+cu130", "BSD-3-Clause"),
    "onnxruntime-gpu": ("1.27.0", "MIT"),
}
PIN = re.compile(r"^([A-Za-z0-9_.-]+)==([^\s#]+)$")


def read_pins(requirements_file: Path, wheel_source: str) -> dict[str, str]:
    if not requirements_file.exists():
        raise SystemExit(f"Missing {requirements_file.name}")

    found = {}
    for line in requirements_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or line == wheel_source:
            continue
        match = PIN.fullmatch(line)
        if not match:
            raise SystemExit(f"Unpinned requirement: {line}")
        found[match[1]] = match[2]
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    found = read_pins(ROOT / "requirements.txt", CPU_WHEEL_SOURCE)
    reviewed = REVIEWED.copy()
    if args.gpu:
        for name in ("onnxruntime", "torch"):
            found.pop(name, None)
            reviewed.pop(name)
        gpu_pins = read_pins(ROOT / "requirements-gpu.txt", GPU_WHEEL_SOURCE)
        if gpu_pins.keys() != GPU_REVIEWED.keys():
            raise SystemExit("GPU dependency list changed; update the license review.")
        found.update(gpu_pins)
        reviewed.update(GPU_REVIEWED)

    if found.keys() != reviewed.keys():
        raise SystemExit("Dependency list changed; update the license review.")

    for name, (expected_version, expected_license) in reviewed.items():
        package = distribution(name)
        observed = package.metadata.get("License-Expression")
        classifiers = package.metadata.get_all("Classifier") or []
        legacy_license = package.metadata.get("License")
        license_matches = observed == expected_license if observed else (
            LICENSE_CLASSIFIERS[expected_license] in classifiers
            or legacy_license == expected_license
            or (legacy_license and legacy_license == LICENSE_METADATA_ALIASES.get(expected_license))
        )
        if package.version != expected_version or found[name] != expected_version or not license_matches:
            raise SystemExit(f"Review {name}: expected {expected_version} / {expected_license}")

    print("PASS: Direct Python dependencies match reviewed OSI-approved licenses.")


if __name__ == "__main__":
    main()
