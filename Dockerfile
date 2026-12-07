# SPDX-FileCopyrightText: 2026 HouHackathon-CHP
# SPDX-License-Identifier: Apache-2.0

FROM python:3.15-slim@sha256:08a4c22c92b79ec821a7ad49768480039ee5b7accac3955228e75366e30abc8e AS cpu-runtime

WORKDIR /service

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app ./app
COPY LICENSE ./LICENSE
COPY scripts/fetch_embedding_model.py scripts/fetch_voice_model.py ./scripts/
ENV OPENCITY_MODEL_DIR=/opt/opencity/models/e5-small
ENV OPENCITY_VOICE_MODEL_DIR=/opt/opencity/models/phowhisper-tiny
RUN python -m scripts.fetch_embedding_model && python -m scripts.fetch_voice_model
COPY third_party/licenses ./third_party/licenses

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

FROM cpu-runtime AS cpu-tts
ENV OPENCITY_TTS_ASSETS=/opt/opencity/models/vieneu-nano
RUN apt-get update \
    && apt-get install -y --no-install-recommends espeak-ng \
    && rm -rf /var/lib/apt/lists/* \
    && python -m app.receipt_tts.assets "$OPENCITY_TTS_ASSETS"

FROM cpu-runtime AS default
