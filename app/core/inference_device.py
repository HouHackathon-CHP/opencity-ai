# SPDX-FileCopyrightText: 2026 HouHackathon-CHP
# SPDX-License-Identifier: Apache-2.0
"""Resolve the requested inference device and check ONNX provider selection."""

from __future__ import annotations

from functools import lru_cache
import os
from pathlib import Path

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import onnxruntime as ort


def inference_device() -> str:
    device = os.getenv("OPENCITY_AI_DEVICE", "cpu")
    if device not in {"cpu", "cuda"}:
        raise RuntimeError("OPENCITY_AI_DEVICE must be cpu or cuda")
    return device


@lru_cache(maxsize=1)
def prepare_cuda() -> None:
    import onnxruntime as ort
    import torch

    if not torch.cuda.is_available() or "CUDAExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("CUDA requires a visible GPU, CUDA PyTorch and ONNX Runtime GPU")
    ort.preload_dlls(directory="")


def onnx_session(path: Path, options: ort.SessionOptions) -> ort.InferenceSession:
    import onnxruntime as ort

    provider = "CPUExecutionProvider"
    providers = [provider]
    if inference_device() == "cuda":
        prepare_cuda()
        provider = "CUDAExecutionProvider"
        providers = [(provider, {
            "device_id": 0,
            "arena_extend_strategy": "kSameAsRequested",
            "cudnn_conv_algo_search": "HEURISTIC",
            "use_tf32": 0,
        })]
    session = ort.InferenceSession(str(path), options, providers=providers)
    if session.get_providers()[0] != provider:
        raise RuntimeError(f"Failed to start {provider} for {path.name}")
    session.disable_fallback()
    return session
