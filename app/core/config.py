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

"""Configuration settings for OpenCity AI Microservice."""

import os
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
MULTITASK_DIR = MODELS_DIR / "phobert_multitask"

INTERNAL_SECRET = os.getenv("INTERNAL_GATEWAY_SECRET", "")
MODEL_VERSION = os.getenv("MODEL_VERSION", "phobert-base-v2-multitask-civic")
TOKEN_PATTERN = re.compile(r"[^\W_]+", re.UNICODE)

# Device configuration (auto-detect CUDA if available, fallback to CPU)
CUDA_AVAILABLE = False
try:
    import torch
    CUDA_AVAILABLE = torch.cuda.is_available()
except ImportError:
    pass

DEVICE = "cuda" if CUDA_AVAILABLE and os.getenv("FORCE_CPU", "0") != "1" else "cpu"
