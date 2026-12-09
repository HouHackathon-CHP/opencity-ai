# SPDX-FileCopyrightText: 2026 HouHackathon-CHP
# SPDX-License-Identifier: Apache-2.0
"""Run the pinned multilingual E5 encoder on the configured local device."""

import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import HTTPException
from tokenizers import Tokenizer

from app.core.model_assets import MODEL_DIR, MODEL_FILES, verify_model_files
from app.core.inference_device import onnx_session


class TextEncoder:
    def __init__(self, directory: Path) -> None:
        verify_model_files(directory, MODEL_FILES)

        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=128)
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id("<pad>"), pad_token="<pad>")

        options = ort.SessionOptions()
        options.intra_op_num_threads = min(4, os.cpu_count() or 1)
        self.session = onnx_session(directory / "model.onnx", options)
        self.input_names = {item.name for item in self.session.get_inputs()}

    def similarities(self, query: str, texts: list[str]) -> list[float]:
        query_vector = self._encode([query])[0]
        unique_texts = list(dict.fromkeys(texts))
        scores = {}
        for start in range(0, len(unique_texts), 16):
            batch = unique_texts[start:start + 16]
            values = self._encode(batch) @ query_vector
            scores.update(zip(batch, map(float, values), strict=True))
        return [scores[text] for text in texts]

    def _encode(self, texts: list[str]) -> np.ndarray:
        tokens = self.tokenizer.encode_batch([f"query: {text}" for text in texts])
        inputs = {
            "input_ids": np.asarray([item.ids for item in tokens], dtype=np.int64),
            "attention_mask": np.asarray([item.attention_mask for item in tokens], dtype=np.int64),
            "token_type_ids": np.asarray([item.type_ids for item in tokens], dtype=np.int64),
        }
        states, = self.session.run(
            ["last_hidden_state"], {name: inputs[name] for name in self.input_names}
        )
        mask = inputs["attention_mask"][..., None].astype(states.dtype)
        vectors = (states * mask).sum(axis=1) / mask.sum(axis=1)
        return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)


@lru_cache(maxsize=1)
def load_encoder() -> TextEncoder:
    return TextEncoder(MODEL_DIR)


def get_encoder() -> TextEncoder:
    try:
        return load_encoder()
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=503, detail="Verified E5 model files are unavailable.") from exc
