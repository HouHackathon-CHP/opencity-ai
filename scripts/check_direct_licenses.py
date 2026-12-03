# SPDX-License-Identifier: Apache-2.0
"""Gate direct dependencies by reviewed version and OSI-approved license metadata."""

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
PIN = re.compile(r"^([A-Za-z0-9_.-]+)==([^\s#]+)$")


def main():
    requirements_file = ROOT / "requirements.txt"
    if not requirements_file.exists():
        raise SystemExit("Missing requirements.txt")

    found = {}
    for line in requirements_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or line == CPU_WHEEL_SOURCE:
            continue
        match = PIN.fullmatch(line)
        if not match:
            raise SystemExit(f"Unpinned requirement: {line}")
        found[match[1]] = match[2]

    if found.keys() != REVIEWED.keys():
        raise SystemExit("Dependency list changed; update the license review.")

    for name, (expected_version, expected_license) in REVIEWED.items():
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
