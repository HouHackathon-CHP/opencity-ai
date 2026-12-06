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

"""Offline Vietnamese speech transcription using PhoWhisper and E5 routing."""

from functools import lru_cache
import io
import os
import re
import wave

import numpy as np
import torch
from fastapi import HTTPException
from transformers import WhisperFeatureExtractor, WhisperForConditionalGeneration, WhisperTokenizerFast

from app.core.inference_device import inference_device, prepare_cuda
from app.core.model_assets import VOICE_MODEL_DIR, VOICE_MODEL_FILES, VOICE_MODEL_VERSION, verify_model_files
from app.schemas.analysis import Example, VoiceTranscribeResponse
from app.services.civic_classifier import classify_text
from app.services.embeddings import TextEncoder

SUPPORTED_SAMPLE_RATES = frozenset({8000, 11025, 16000, 22050, 24000, 32000, 44100, 48000})

UNIT_LABELS = ["transport", "infrastructure", "environment", "intake"]
UNIT_EXAMPLES = [
    Example(label="infrastructure", text="đèn đường hỏng không sáng cần sửa chiếu sáng"),
    Example(label="infrastructure", text="ổ gà mặt đường xuống cấp vỉa hè hư hỏng"),
    Example(label="infrastructure", text="cống thoát nước tắc ngập đường dây điện hỏng"),
    Example(label="environment", text="rác thải không được thu gom ô nhiễm mùi hôi"),
    Example(label="environment", text="cây xanh gãy đổ cành cây nguy hiểm"),
    Example(label="environment", text="nước thải khói bụi ô nhiễm môi trường"),
    Example(label="transport", text="ùn tắc giao thông xe cộ kẹt đường"),
    Example(label="transport", text="đèn tín hiệu giao thông không hoạt động"),
    Example(label="transport", text="xe buýt chậm tuyến xe lấn chiếm vỉa hè"),
    Example(label="intake", text="kiến nghị khác cần được tiếp nhận và xem xét"),
    Example(label="intake", text="thủ tục hành chính thông tin chung cần hỗ trợ"),
]

URGENCY_LABELS = ["high", "normal", "low"]
URGENCY_EXAMPLES = [
    Example(label="high", text="dây điện đứt nguy hiểm có người bị thương cần xử lý khẩn cấp"),
    Example(label="high", text="cây đổ chắn đường gây tai nạn nguy hiểm ngập sâu cháy nổ"),
    Example(label="normal", text="đèn đường hỏng rác thải tồn đọng ổ gà cần bảo trì"),
    Example(label="low", text="đề xuất cải thiện cảnh quan góp ý thêm biển chỉ dẫn"),
]

UNIT_TO_CATEGORY = {
    "transport": "Giao thông",
    "infrastructure": "Hạ tầng",
    "environment": "Môi trường",
    "intake": "Khác",
}


class VietnameseSpeechRecognizer:
    def __init__(
        self,
        features: WhisperFeatureExtractor,
        tokenizer: WhisperTokenizerFast,
        model: WhisperForConditionalGeneration,
    ) -> None:
        self.features = features
        self.tokenizer = tokenizer
        self.model = model

    def recognize(self, waveform: np.ndarray, sample_rate: int) -> str:
        target_rate = self.features.sampling_rate
        if sample_rate != target_rate:
            step = sample_rate / target_rate
            indices = np.arange(max(1, round(len(waveform) / step))) * step
            waveform = np.interp(indices, np.arange(len(waveform)), waveform).astype(np.float32)

        inputs = self.features(
            waveform,
            sampling_rate=target_rate,
            truncation=False,
            padding="max_length",
            return_attention_mask=True,
            return_tensors="pt",
        ).to(self.model.device)
        with torch.inference_mode():
            tokens = self.model.generate(
                **inputs,
                language="vi",
                task="transcribe",
                return_timestamps=len(waveform) > self.features.n_samples,
            )
        return self.tokenizer.batch_decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]


@lru_cache(maxsize=1)
def load_voice_recognizer() -> VietnameseSpeechRecognizer:
    """Load the verified VinAI PhoWhisper checkpoint on the configured device."""
    model_path = verify_model_files(VOICE_MODEL_DIR, VOICE_MODEL_FILES)
    device = inference_device()
    if device == "cuda":
        prepare_cuda()
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    return VietnameseSpeechRecognizer(
        WhisperFeatureExtractor.from_pretrained(model_path, local_files_only=True),
        WhisperTokenizerFast.from_pretrained(model_path, local_files_only=True),
        WhisperForConditionalGeneration.from_pretrained(
            model_path, local_files_only=True, use_safetensors=False, weights_only=True
        ).to(device).eval(),
    )


def get_voice_recognizer() -> VietnameseSpeechRecognizer:
    """FastAPI dependency ensuring the pinned PhoWhisper model is ready."""
    try:
        return load_voice_recognizer()
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=503, detail="Verified voice model files are unavailable.") from exc


def decode_wav_audio(audio_bytes: bytes) -> tuple[np.ndarray, int, float]:
    """Decode uncompressed PCM WAV bytes into a normalized mono float32 waveform."""
    if len(audio_bytes) < 12 or audio_bytes[:4] != b"RIFF" or audio_bytes[8:12] != b"WAVE":
        raise HTTPException(
            status_code=415,
            detail="Định dạng âm thanh chưa được hỗ trợ. Vui lòng gửi tệp WAV PCM.",
        )

    try:
        with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
            channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            framerate = wf.getframerate()
            nframes = wf.getnframes()
            comptype = wf.getcomptype()
            raw = wf.readframes(nframes)
    except (wave.Error, EOFError, ValueError) as exc:
        raise HTTPException(status_code=422, detail="Tệp WAV không hợp lệ hoặc bị hỏng.") from exc

    if comptype != "NONE" or channels < 1 or sampwidth not in {1, 2, 3, 4}:
        raise HTTPException(status_code=422, detail="Chỉ hỗ trợ WAV PCM 8/16/24/32-bit.")
    if len(raw) != nframes * channels * sampwidth:
        raise HTTPException(status_code=422, detail="Tệp WAV thiếu dữ liệu mẫu.")
    if framerate not in SUPPORTED_SAMPLE_RATES:
        raise HTTPException(
            status_code=422,
            detail=f"Tần số lấy mẫu {framerate} Hz không được hỗ trợ.",
        )

    if sampwidth == 1:
        samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sampwidth == 3:
        raw_u8 = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        signed = (
            raw_u8[:, 0].astype(np.int32)
            | (raw_u8[:, 1].astype(np.int32) << 8)
            | (raw_u8[:, 2].astype(np.int32) << 16)
        )
        signed = np.where(signed & 0x800000, signed - 0x1000000, signed)
        samples = signed.astype(np.float32) / 8388608.0
    else:
        samples = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0

    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1).astype(np.float32)

    if samples.size == 0:
        raise HTTPException(status_code=422, detail="Tệp âm thanh không chứa dữ liệu mẫu.")

    max_amp = float(np.abs(samples).max())
    if max_amp > 1e-4:
        samples = (samples / max_amp) * 0.9

    duration = round(len(samples) / float(framerate), 2)
    return samples.astype(np.float32, copy=False), framerate, duration


def generate_suggested_title(text: str) -> str:
    """Extract a concise civic report title from spoken Vietnamese transcription."""
    clean = " ".join(text.split())
    clean = re.sub(
        r"^(tôi muốn phản ánh là|tôi xin phản ánh|phản ánh là|báo cáo là)\s+",
        "",
        clean,
        flags=re.I,
    )
    first_sentence = re.split(r"[.?!;\n]", clean)[0].strip() if clean else ""
    words = first_sentence.split()
    if len(words) > 10:
        return " ".join(words[:10]) + "…"
    return first_sentence[:80] if first_sentence else "Phản ánh bằng giọng nói"


def _classify_transcript(encoder: TextEncoder, text: str, labels: list[str], examples: list[Example], default: str) -> str:
    scores = encoder.similarities(text, [item.text for item in examples])
    ranked, signals = classify_text(labels, examples, scores)
    return ranked[0]["label"] if signals and ranked else default


def transcribe_audio(
    audio_bytes: bytes, encoder: TextEncoder, recognizer: VietnameseSpeechRecognizer
) -> VoiceTranscribeResponse:
    """Transcribe WAV speech via PhoWhisper and suggest unit and urgency via E5."""
    waveform, sample_rate, duration = decode_wav_audio(audio_bytes)

    if float(np.abs(waveform).max()) < 1e-4:
        return VoiceTranscribeResponse(
            text="Không phát hiện giọng nói rõ ràng.",
            suggested_title="Phản ánh bằng giọng nói",
            suggested_category="Khác",
            suggested_unit="intake",
            urgency="normal",
            duration_seconds=duration,
            model_version=VOICE_MODEL_VERSION,
        )

    raw_text = recognizer.recognize(waveform, sample_rate=sample_rate)
    transcription = " ".join(raw_text.split())
    if not transcription:
        transcription = "Âm thanh không rõ hoặc không có lời nói."
        top_unit = "intake"
        urgency = "normal"
    else:
        top_unit = _classify_transcript(encoder, transcription, UNIT_LABELS, UNIT_EXAMPLES, "intake")
        urgency = _classify_transcript(encoder, transcription, URGENCY_LABELS, URGENCY_EXAMPLES, "normal")

    return VoiceTranscribeResponse(
        text=transcription,
        suggested_title=generate_suggested_title(transcription),
        suggested_category=UNIT_TO_CATEGORY.get(top_unit, "Khác"),
        suggested_unit=top_unit,
        urgency=urgency,
        duration_seconds=duration,
        model_version=VOICE_MODEL_VERSION,
    )
