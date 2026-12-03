# Changelog

## Unreleased

- Dùng Multilingual E5 Small (`MIT`) đã ghim revision và SHA-256 qua ONNX Runtime CPU thay cho checkpoint dẫn xuất từ PhoBERT-base-v2 (`AGPL-3.0-or-later`).
- Dùng `vinai/PhoWhisper-tiny` (`BSD-3-Clause`) chuyên nhận dạng giọng nói tiếng Việt từ WAV PCM trên CPU. Ghim phiên bản và SHA-256 của trọng số chính chủ. Bản `1.0.0` dùng mô hình Wav2Vec2 giới hạn sử dụng thương mại.
- Gỡ bỏ trọng số nhị phân đóng gói trong Git, chuẩn hóa kiểm tra giấy phép phụ thuộc trực tiếp trong `scripts/check_direct_licenses.py`.
- Thêm demo đọc biên nhận bằng VieNeu-TTS v3 Nano chuyên tiếng Việt. Demo tạo tệp WAV 24 kHz trên CPU với giọng mẫu do upstream phát hành.

## 1.0.0

- Phát hành API gợi ý phân luồng và so khớp phản ánh.
