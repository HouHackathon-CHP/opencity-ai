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

FROM python:3.12-slim@sha256:cb33f7f771ecec2ef1225cf39b159591a040391bd73e4c01f00fdfc4c47611d2 AS cpu-runtime

WORKDIR /service

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app ./app
COPY LICENSE ./LICENSE
COPY scripts/fetch_embedding_model.py scripts/fetch_voice_model.py ./scripts/
ENV OPENCITY_MODEL_DIR=/opt/opencity/models/e5-small
ENV OPENCITY_VOICE_MODEL_DIR=/opt/opencity/models/phowhisper-tiny
RUN python -m scripts.fetch_embedding_model && python -m scripts.fetch_voice_model
COPY LICENSES ./LICENSES

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

FROM cpu-runtime AS cpu-tts
ENV OPENCITY_TTS_ASSETS=/opt/opencity/models/vieneu-nano
RUN apt-get update \
    && apt-get install -y --no-install-recommends espeak-ng \
    && rm -rf /var/lib/apt/lists/* \
    && python -m app.receipt_tts.assets "$OPENCITY_TTS_ASSETS"

FROM cpu-runtime AS default
