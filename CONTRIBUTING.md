<!-- SPDX-FileCopyrightText: 2026 HouHackathon-CHP
     SPDX-License-Identifier: Apache-2.0 -->

<!-- REUSE-IgnoreStart -->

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
# Hướng dẫn Đóng góp Dự án (OpenCity AI)

Xin chân thành cảm ơn sự quan tâm và góp sức của bạn cho **OpenCity AI**!
Chúng tôi luôn chào đón mọi hình thức đóng góp, bao gồm báo cáo lỗi, gợi ý cải tiến, tối ưu mô hình NLP/ASR và gửi Pull Request.

## Thông báo Lỗi / Đề xuất Cải tiến

- Xác minh rằng vấn đề của bạn chưa được ai khác báo cáo trước đó.
- Sử dụng tiêu đề cụ thể và dễ hiểu.
- Cung cấp thông tin đầy đủ: môi trường sử dụng (Python, CUDA/CPU, phiên bản PyTorch), các bước để tái tạo lỗi, kết quả mong muốn và kết quả thực tế.

## Quy trình Pull Request

1. Tạo bản sao (Fork) của repository này.
2. Khởi tạo nhánh làm việc mới từ `dev` hoặc `main` (ví dụ: `fix/sua-loi-abc` hoặc `feature/bo-sung-xyz`).
3. Thực hiện các commit theo chuẩn [Conventional Commits](https://www.conventionalcommits.org/) (`feat:`, `fix:`, `docs:`, `refactor:`, `test:`, `ci:`) để hệ thống `git-cliff` tự động tổng hợp `CHANGELOG.md`.
4. Chạy kiểm thử và kiểm tra giấy phép thư viện trước khi gửi PR:
   ```bash
   python -m pytest -q
   python scripts/check_direct_licenses.py
   ```
5. Đẩy (Push) code lên fork cá nhân và khởi tạo Pull Request kèm mô tả rõ ràng những thay đổi đã thực hiện.

## Tiêu chuẩn Code

- Tuân thủ quy ước Python / FastAPI / Pydantic trong dự án và giữ header `# SPDX-License-Identifier: Apache-2.0` ở các file mã nguồn mới.
- Chỉ sử dụng các thư viện và trọng số mô hình có giấy phép mã nguồn mở tương thích với Apache-2.0 (đã được kiểm tra qua `scripts/check_direct_licenses.py`).
- Bổ sung comment giải thích cho những đoạn xử lý mô hình hoặc logic phức tạp.
- Xây dựng test case trong `tests/` cho các tính năng mới hoặc lỗi đã sửa.

## Nguyên tắc Cộng đồng

- Thể hiện sự tôn trọng đối với mọi thành viên (xem thêm [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)).
- Duy trì phong cách giao tiếp văn minh, mang tính xây dựng.
- Luôn ghi nhớ rằng chúng ta đang cùng nhau phát triển cộng đồng OpenCity.

## Liên hệ Hỗ trợ

Khi gặp khó khăn hoặc có thắc mắc, bạn có thể tạo issue mới hoặc liên lạc trực tiếp với team phát triển qua **Email**: hotro@opencity.id.vn.

<!-- REUSE-IgnoreEnd -->
