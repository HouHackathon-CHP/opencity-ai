# SPDX-FileCopyrightText: 2026 HouHackathon-CHP
# SPDX-License-Identifier: Apache-2.0
# Preset-only adaptation of the VieNeu-TTS v3 Nano sampling procedure.
# Original project by Phạm Nguyễn Ngọc Bảo. See NOTICE.md.
"""Generate a 24 kHz Vietnamese read-back using the pinned VieNeu Nano models."""

import argparse
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import time
import unicodedata
import wave
from functools import lru_cache

import numpy as np
import onnxruntime as ort

from app.core.inference_device import onnx_session
from app.receipt_tts.assets import REVISION, verify_assets


EXAMPLE_TEXT = "Phản ánh của bạn đã được tiếp nhận."
SAMPLE_RATE = 24000
STEPS = 16
SEED = 2026


class VietnameseReadback:
    def __init__(self, assets: Path, espeak="espeak-ng"):
        verify_assets(assets)
        self.espeak = espeak
        self.config = json.loads((assets / "config.json").read_text(encoding="utf-8"))
        presets = json.loads((assets / "voices_v3_nano.json").read_text(encoding="utf-8"))["presets"]
        self.speaker = np.asarray(presets["Adam"]["speaker_emb"], dtype=np.float32)[None]
        self.style = np.asarray(presets["Adam"]["style"], dtype=np.float32)[None]
        with np.load(assets / "constants.npz", allow_pickle=False) as constants:
            self.null_style = constants["null_style"].astype(np.float32)[None]
            self.null_speaker = constants["null_spk"].astype(np.float32)[None]

        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")

        def session(name):
            return onnx_session(assets / f"{name}.onnx", options)

        self.encoder = session("text_encoder")
        self.duration = session("duration_predictor")
        self.estimator = session("vector_estimator")
        self.decoder = session("codec_decoder")
        self.unconditional = self.conditioning([], self.null_style, self.null_speaker)

    def conditioning(self, phones, style, speaker):
        ids = np.array([[self.config["bos_id"], *phones, self.config["eos_id"]]], dtype=np.int64)
        context = self.encoder.run(None, {"ids": ids, "style": style})[0]
        return {"ctx": context, "ctx_mask": ids != self.config["pad_id"], "style": style, "spk": speaker}

    def synthesize(self, text: str) -> bytes:
        text = unicodedata.normalize("NFC", text.strip())
        if not 1 <= len(text) <= 120 or not any(c.isalpha() for c in text):
            raise ValueError("Supply 1–120 characters of Vietnamese text containing at least one letter")
        phones = subprocess.run(
            [self.espeak, "-q", "--ipa", "-v", "vi", "--stdin"],
            input=text, capture_output=True, check=True, timeout=8, encoding="utf-8",
        ).stdout
        phones = " ".join(phones.split()) + (text[-1] if text[-1] in ".?!" else ".")
        vocab = self.config["vocab"]
        if len(phones) <= 1 or any(p not in vocab for p in phones):
            raise ValueError("The input produced phonemes outside the Vietnamese Nano vocabulary")
        condition = self.conditioning([vocab[p] for p in phones], self.style, self.speaker)
        duration_input = {key: condition[key] for key in ("ctx", "ctx_mask", "spk")}
        log_seconds = self.duration.run(None, duration_input)[0].item()
        seconds = float(np.exp(log_seconds))
        if not 0 < seconds <= 15:
            raise ValueError("Split the message into shorter sentences for the 15-second Nano window")
        frames = max(2, round(seconds * self.config["flow_fps"]))
        rng = np.random.default_rng(SEED)
        latent = rng.standard_normal((1, 144, frames)).astype(np.float32)
        for step in range(STEPS):
            shared = {"x": latent, "t": np.array([step / STEPS], dtype=np.float32)}
            voiced = self.estimator.run(None, {**shared, **condition})[0]
            base = self.estimator.run(None, {**shared, **self.unconditional})[0]
            latent += (base + self.config["cfg_default"] * (voiced - base)) / STEPS
        audio = self.decoder.run(None, {"x": latent})[0].ravel()
        if not np.isfinite(audio).all() or not np.any(np.abs(audio) > 0.001):
            raise ValueError("The neural codec produced an invalid or silent waveform")
        pcm = np.rint(np.clip(audio, -1, 1) * 32767).astype("<i2")
        output = BytesIO()
        with wave.open(output, "wb") as wav:
            wav.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
            wav.writeframes(pcm.tobytes())
        return output.getvalue()


@lru_cache(maxsize=1)
def load_readback() -> VietnameseReadback | None:
    assets = os.getenv("OPENCITY_TTS_ASSETS", "").strip()
    return VietnameseReadback(Path(assets)) if assets else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--text", default=EXAMPLE_TEXT)
    parser.add_argument("--espeak", default="espeak-ng", help="Vietnamese text-to-IPA executable")
    args = parser.parse_args()
    start = time.monotonic()
    engine = VietnameseReadback(args.assets, args.espeak)
    ready = time.monotonic()
    wav = engine.synthesize(args.text)
    elapsed = time.monotonic() - ready
    args.output.write_bytes(wav)
    with wave.open(BytesIO(wav), "rb") as reader:
        duration = reader.getnframes() / reader.getframerate()
    print(json.dumps({"model_revision": REVISION, "voice": "Adam", "seed": SEED,
                      "sample_rate_hz": SAMPLE_RATE, "audio_seconds": duration,
                      "load_seconds": round(ready - start, 3), "inference_seconds": round(elapsed, 3)}))


if __name__ == "__main__":
    main()
