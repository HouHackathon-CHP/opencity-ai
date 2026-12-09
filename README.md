<!-- SPDX-FileCopyrightText: 2026 HouHackathon-CHP
     SPDX-License-Identifier: Apache-2.0 -->
<div align="center">

<img src="docs/assets/brand/logo-3d.png" alt="OpenCity" width="140">

# OpenCity AI

**Dịch vụ phân luồng và nhận dạng giọng nói phản ánh (E5 Small, PhoWhisper Base) cho nền tảng OpenCity.**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](requirements.txt)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)](app/main.py)
[![Changelog](https://img.shields.io/badge/Changelog-git--cliff-blue.svg)](CHANGELOG.md)
[![Website](https://img.shields.io/badge/Website-opencity.id.vn-0284c7.svg)](https://opencity.id.vn/)
[![Docs](https://img.shields.io/badge/Docs-OpenCity_%26_DX--OS-10b981.svg)](https://houhackathon-chp.github.io/opencity-documents/)

</div>

Dịch vụ phân luồng và nhận dạng giọng nói phản ánh của OpenCity:
- Văn bản: [Multilingual E5 Small](https://huggingface.co/intfloat/multilingual-e5-small) (`MIT`) mã hóa văn bản tiếng Việt thành embedding qua ONNX Runtime CPU để xếp hạng đơn vị, mức cần chú ý và phát hiện trùng lặp không gian–thời gian.
- Nhận dạng giọng nói: [PhoWhisper Base](https://huggingface.co/vinai/PhoWhisper-base) (`BSD-3-Clause`) của VinAI được tinh chỉnh cho tiếng Việt. Dịch vụ chạy mô hình trên CPU, nhận tệp WAV PCM và dùng E5 để gợi ý tiêu đề, lĩnh vực, đơn vị và mức ưu tiên.
- Tổng hợp giọng nói: VieNeu-TTS v3 Nano (`Apache-2.0`) đọc biên nhận tiếng Việt. Cấu hình GPU khởi tạo model cùng dịch vụ AI và trả WAV 24 kHz qua API nội bộ. [Demo CLI và nguồn mô hình](examples/vietnamese-tts/README.md).

Cán bộ vẫn quyết định việc phân công và xác nhận trùng lặp.

## Dựng từ nguồn

Đặt repo này cạnh `dxos-core` và `opencity-backend` để chạy Docker Compose theo
[hướng dẫn dự thi](https://github.com/HouHackathon-CHP/dxos-core/blob/feat/olp-2026/docs/olp-2026.md).
Ảnh Docker tải trọng số và tokenizer trực tiếp từ bản upstream đã ghim,
sau đó kiểm tra SHA‑256. Bản demo Compose mặc định chạy E5 và PhoWhisper trên CPU. Khi dùng script tự chọn thiết bị của OpenCity, E5, PhoWhisper và VieNeu Nano cùng chạy trên GPU được chọn hoặc CPU nếu máy chủ không thấy GPU NVIDIA. [Cấu hình phần cứng của OpenCity](https://github.com/HouHackathon-CHP/opencity-backend/blob/feat/olp-2026/docs/photo-check.md).

Chạy riêng bằng Python 3.10+ từ thư mục repo:

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m scripts.fetch_embedding_model
python -m scripts.fetch_voice_model
uvicorn app.main:app --host 127.0.0.1 --port 8090
```

Trên Windows, lệnh kích hoạt môi trường ảo là `.venv\Scripts\Activate.ps1`.
Có thể đặt `OPENCITY_MODEL_DIR` và `OPENCITY_VOICE_MODEL_DIR` trước khi chạy hai lệnh tải
và Uvicorn. Mặc định Python lưu ở `~/.cache/opencity/e5-small` và `~/.cache/opencity/phowhisper-base`.

Docker tải các trọng số upstream đã ghim. Kho Git lưu mã nguồn, revision và checksum cho E5, PhoWhisper và VieNeu Nano. Chỉ đưa checkpoint do nhóm huấn luyện lên GitHub sau khi đối chiếu giấy phép mô hình nền, quyền dùng dữ liệu và quyền phân phối checkpoint. Lượt thử nghiệm E5 trên bộ tổng hợp giữ nguyên encoder và huấn luyện đầu phân loại riêng.

## API và kiểm thử

- `GET /health` báo cả model văn bản và giọng nói đang dùng, phiên bản và thiết bị. Trả về 503 nếu thiếu tệp hoặc SHA‑256 sai.
- `POST /analyze` nhận nội dung, nhãn, ví dụ tham chiếu và hồ sơ ứng viên. Nhãn đô thị đã có mô tả nghiệp vụ; có thể bổ sung hồ sơ tham chiếu đã duyệt. Trả về `model_version`, `ranked_labels`, `signals` và `similar`.
- `POST /capabilities/classify` là hợp đồng `dxos.ai.classification.v1` dùng chung: nhãn và ví dụ do gói nghiệp vụ cung cấp, không cố định lĩnh vực đô thị. Trả xếp hạng E5, phiên bản, `advisory: true` và `abstained` khi không có tham chiếu phù hợp. Điểm không phải xác suất đã hiệu chuẩn. Core cung cấp mặt ngoài `/api/intelligence/classify`, kiểm tra quyền/scope và lưu input/output trong audit; AI vẫn nằm trong repo riêng. Route này bắt buộc secret và tenant, dùng `INTELLIGENCE_PROVIDER_SECRET` riêng (fallback secret nội bộ khi chưa cấu hình riêng).
- `POST /transcribe` nhận tệp WAV PCM (`audio`), chuyển giọng nói tiếng Việt thành văn bản bằng PhoWhisper và chạy phân luồng sơ bộ bằng E5. Khi không có lời nói, văn bản và tiêu đề rỗng. Khi thiếu tín hiệu, các trường gợi ý tương ứng trả về `null`.
- `POST /synthesize` nhận JSON chứa `text` tối đa 120 ký tự và trả WAV tiếng Việt khi image GPU đã nạp VieNeu Nano.
- Backend gửi `X-Internal-Secret` và `X-DXOS-Tenant` trong stack Compose. Giữ service trong mạng nội bộ.

```bash
python -m pip install -r requirements-dev.txt
python -m scripts.fetch_embedding_model
python -m scripts.fetch_voice_model
python scripts/check_direct_licenses.py
python -m pytest -q
```

Mã nguồn do đội phát triển dùng [Apache-2.0](LICENSE). Bản dựng hiện tại tải trọng số E5 theo MIT và PhoWhisper Base theo BSD-3-Clause từ các revision đã ghim. Các thư viện trực tiếp và demo VieNeu-TTS có thông báo riêng.
Xem [giấy phép và nguồn gốc](docs/license-audit.md) để biết phiên bản, checksum và phạm vi kiểm tra.
