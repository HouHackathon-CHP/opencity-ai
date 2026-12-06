<!-- Copyright 2026 HouHackathon-CHP

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License. -->

# Giấy phép dịch vụ OpenCity AI

Mã nguồn do đội phát triển dùng [Apache-2.0](../LICENSE).

| Thành phần | Phiên bản | Giấy phép theo nguồn upstream |
| --- | --- | --- |
| [Multilingual E5 Small](https://huggingface.co/intfloat/multilingual-e5-small/tree/614241f622f53c4eeff9890bdc4f31cfecc418b3) | 614241f622f53c4eeff9890bdc4f31cfecc418b3 | MIT |
| [PhoWhisper Tiny (VinAI)](https://huggingface.co/vinai/PhoWhisper-tiny/tree/cc51d32be916efebde04ff549854fa1741cb5c02) | cc51d32be916efebde04ff549854fa1741cb5c02 | BSD-3-Clause theo model card và [kho chính chủ](https://github.com/VinAIResearch/PhoWhisper/blob/main/LICENSE) |
| [ONNX Runtime](https://onnxruntime.ai/) | 1.23.2 | MIT |
| [PyTorch CPU](https://github.com/pytorch/pytorch/blob/v2.12.1/LICENSE) | 2.12.1+cpu | BSD-3-Clause ở cấp dự án |
| [Hugging Face Transformers](https://github.com/huggingface/transformers/blob/v5.12.1/LICENSE) | 5.12.1 | Apache-2.0 |
| [Hugging Face Tokenizers](https://github.com/huggingface/tokenizers/blob/main/LICENSE) | 0.22.2 | Apache-2.0 |
| [NumPy](https://numpy.org/doc/stable/license.html) | 2.2.6 | BSD-3-Clause ở cấp dự án |
| [FastAPI](https://github.com/fastapi/fastapi) | 0.115.0 | MIT |
| [Uvicorn](https://github.com/encode/uvicorn) | 0.32.0 | BSD-3-Clause |
| [Pydantic](https://github.com/pydantic/pydantic) | 2.9.2 | MIT |
| [python-multipart](https://github.com/Kludex/python-multipart) | 0.0.32 | Apache-2.0 |

Bản nguồn chứa [revision và SHA-256 của cả hai bộ tệp mô hình](../app/core/model_assets.py).
Các script cài đặt tải trọng số và tokenizer từ kho của tác giả và lưu ngoài cây mã nguồn. Dịch vụ
kiểm tra lại SHA-256 trước khi nạp. E5 chạy qua ONNX Runtime và PhoWhisper chạy qua PyTorch CPU
với chế độ chỉ nạp trọng số (`weights_only=True`). Bộ nhận dạng giọng nói đọc PCM WAV bằng module `wave` chuẩn của Python.

Ghi công mô hình:
- Liang Wang, Nan Yang, Xiaolong Huang, Linjun Yang, Rangan Majumder và Furu Wei theo [bài báo Multilingual E5 Text Embeddings](https://arxiv.org/abs/2402.05672).
- Thanh-Thien Le, Linh The Nguyen và Dat Quoc Nguyen (VinAI) theo [PhoWhisper, ICLR 2024 Tiny Papers](https://github.com/VinAIResearch/PhoWhisper#citation).
- Alec Radford và cộng sự (OpenAI) theo [bài báo Robust Speech Recognition via Large-Scale Weak Supervision](https://arxiv.org/abs/2212.04356).

Model card E5 chỉ rõ mô hình nền [Microsoft Multilingual MiniLM](https://huggingface.co/microsoft/Multilingual-MiniLM-L12-H384) cũng mang nhãn MIT. Image kèm [thông báo MIT của UniLM](../LICENSES/Microsoft-UniLM-MIT.txt) từ [kho tác giả E5 và MiniLM](https://github.com/microsoft/unilm/blob/master/LICENSE).

VinAI tinh chỉnh PhoWhisper từ Whisper của OpenAI. [Model card Whisper Tiny](https://huggingface.co/openai/whisper-tiny) ghi Apache-2.0, còn [kho gốc OpenAI](https://github.com/openai/whisper#license) công bố mã và trọng số theo MIT. Image kèm toàn văn [Apache-2.0](../LICENSE), [BSD-3-Clause của VinAI](../LICENSES/PhoWhisper-BSD-3-Clause.txt) và [MIT của OpenAI](../LICENSES/OpenAI-Whisper-MIT.txt).

`scripts/check_direct_licenses.py` đối chiếu các phụ thuộc Python trực tiếp đã ghim với
metadata của gói cài đặt. Các kết luận về mô hình dựa trên thông báo do upstream công bố. Phạm vi rà soát này là tệp mô hình đã ghim và phụ thuộc Python trực tiếp. Dữ liệu huấn luyện, phụ thuộc gián tiếp và các gói hệ điều hành trong image cần được xem theo giấy phép riêng.

## Demo đọc biên nhận tiếng Việt

[VieNeu-TTS v3 Nano](https://huggingface.co/pnnbao-ump/VieNeu-TTS-v3-Nano/tree/aba295eb96a6fa6003ebe417cc1f2802a7adc1dc) phát hành trọng số, codec và giọng mẫu theo Apache-2.0. Demo CLI tải trọng số ngoài cây mã nguồn. Xem [ghi công và giấy phép riêng](../examples/vietnamese-tts/NOTICE.md) cho mô hình, giọng mẫu, thư viện và gói chuyển âm vị tiếng Việt.

## Cấu hình GPU

Image GPU tải các tệp mô hình đã ghim và xác minh SHA-256 tại lúc build. ONNX Runtime GPU 1.27.0 (MIT) chạy E5 và VieNeu Nano. PyTorch 2.12.1+cu130 (BSD-3-Clause) chạy PhoWhisper và cung cấp các thư viện CUDA cho ONNX Runtime. CUDA và cuDNN chịu điều khoản riêng của NVIDIA. eSpeak NG (GPL-3.0-or-later) là tiến trình riêng chuyển văn bản thành âm vị. Danh mục giấy phép áp dụng cho phụ thuộc trực tiếp và các tệp mô hình đã ghim. [ONNX Runtime](https://github.com/microsoft/onnxruntime/blob/v1.27.0/LICENSE) · [PyTorch](https://github.com/pytorch/pytorch/blob/v2.12.1/LICENSE) · [Điều khoản NVIDIA](https://docs.nvidia.com/cuda/eula/index.html) · [eSpeak NG](https://github.com/espeak-ng/espeak-ng/blob/master/COPYING).

## Các bản lịch sử

- Tag `1.0.0` chứa checkpoint Wav2Vec2. [Model card](https://huggingface.co/nguyenvulebinh/wav2vec2-base-vietnamese-250h#model-parameters-license) ghi CC BY-NC 4.0, còn [tệp giấy phép trong kho mô hình](https://huggingface.co/nguyenvulebinh/wav2vec2-base-vietnamese-250h/blob/main/CC-BY-NC-SA-4.0.txt) ghi CC BY-NC-SA 4.0. Cả hai giới hạn mục đích thương mại. Bản ứng viên dùng PhoWhisper Tiny.
- Tag `1.0.0` chứa trọng số tinh chỉnh từ [PhoBERT-base-v2, AGPL v3 trở lên](https://huggingface.co/vinai/phobert-base-v2#license) và bộ phân loại thử nghiệm `civic_classifier.joblib`. Bản ứng viên đã loại cả hai tệp trọng số và dùng E5. Các script trong `training/` giữ tài liệu thực nghiệm PhoBERT, tách khỏi pipeline dựng image và CI hiện tại.
- Các tag và Git LFS lịch sử vẫn có thể chứa tệp cũ. Dùng đúng nhánh bản thi để tạo gói mã nguồn.
