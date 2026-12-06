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

# Đọc xác nhận bằng giọng tiếng Việt trên máy chủ

Ví dụ tạo âm thanh tổng hợp từ câu “Phản ánh của bạn đã được tiếp nhận.” Có thể thay câu bằng `--text`. Bộ chuyển âm vị tiếng Việt xử lý văn bản, rồi mô hình flow-matching VieNeu-TTS v3 Nano 48 triệu tham số và bộ giải mã thần kinh tạo dạng sóng. Đầu ra là WAV PCM 16 bit, mono, 24 kHz, dùng giọng mẫu Adam.

## Chuẩn bị một lần

Dùng Ubuntu 24.04 x86-64, Python 3.12 với mô-đun `venv` và gói `espeak-ng=1.51+dfsg-12build1` từ kho Ubuntu. Chạy từ thư mục ví dụ trên máy chủ. Lưu môi trường, mô hình (khoảng 271 MiB) và bản ghi bên ngoài checkout.

```sh
work="$HOME/.cache/opencity-vietnamese-tts"
mkdir -p "$work"
python3.12 -m venv "$work/venv"
"$work/venv/bin/pip" install --only-binary=:all: --require-hashes -r requirements.txt
"$work/venv/bin/python" fetch_assets.py "$work/assets"
```

## Tạo bản đọc ngoại tuyến

```sh
"$work/venv/bin/python" readback.py --assets "$work/assets" --output "$work/receipt.wav"
"$work/venv/bin/python" readback.py --assets "$work/assets" --output "$work/repair.wav" \
  --text "Thiết bị đã được sửa xong."
```

Mỗi lượt nhận một câu ngắn tối đa 120 ký tự. Nếu thời lượng dự đoán vượt 15 giây, hãy chia thành các câu ngắn. JSON trên stdout cung cấp revision, seed, thời lượng âm thanh, thời gian nạp mô hình và thời gian suy luận. Seed 2026 và 16 bước lấy mẫu giúp đối chiếu kết quả trên cùng cấu hình CPU. Chất lượng tiếng Anh xen tiếng Việt phụ thuộc vào cách phát âm của mô hình thử nghiệm và bộ âm vị.

Khi nạp mô hình, bộ đọc kiểm tra SHA-256 của từng tài sản trước khi mở đồ thị ONNX. Hai lượt chạy câu mẫu trên cùng máy chủ tạo tệp dài 1,856 giây có cùng SHA-256 `27bf89b9f6768746189151f278d1daf5f3bc296035103c7ce1382ae213852a32`. Trong phép kiểm tra vòng kín bằng container Linux tắt mạng, PhoWhisper đọc lại đúng câu tiếng Việt, kể cả dấu thanh và dấu chấm, khi so sánh không phân biệt chữ hoa/thường. Phép kiểm tra này dùng một câu xác nhận mẫu.

[Nguồn, quyền dùng giọng và giấy phép](NOTICE.md)
