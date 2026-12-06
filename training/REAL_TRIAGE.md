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

# Huấn luyện phân loại phản ánh, đánh giá mức khẩn và phát hiện phản ánh trùng

Lệnh này dùng văn bản phản ánh thật đã khử thông tin nhận dạng và quyết định nghiệp vụ đã được con người xác nhận. Người quản lý dữ liệu đối chiếu các tham chiếu trong manifest với bản ghi nguồn, quyền sử dụng cho huấn luyện, kết quả kiểm tra riêng tư và sổ duyệt nhãn. Trang đọc công khai, trường `review_ref` tự điền, điểm tương đồng, độ giống từ khóa hay nhãn do mô hình dự đoán đều thiếu bằng chứng cho bước đối chiếu này. Kiểm tra tự động dưới đây xác minh cấu trúc và các ràng buộc giữa bản ghi. Chỉ người có quyền truy cập bằng chứng gốc mới xác minh được nguồn và quyết định của người duyệt.

## Manifest riêng tư

Tệp JSON UTF-8 là một object chứa `schema_version` bằng số nguyên `2` và ba mảng không rỗng. Mỗi dòng trong bảng mô tả một phần tử của mảng. Định danh và tham chiếu dùng chuỗi không rỗng. Giữ manifest và tài liệu nguồn ngoài kho mã.

| Mảng | Trường | Ý nghĩa |
| --- | --- | --- |
| `sources` | `id`, `provenance_ref`, `training_permission_ref`, `privacy_review_ref` | Mã nguồn nội bộ, tham chiếu tới bản xuất có phiên bản, bằng chứng quyền huấn luyện hoặc đồng thuận tương ứng, biên bản duyệt riêng tư. |
| `reports` | `id`, `source_id`, `source_record_ref`, `incident_id`, `split`, `text`, `category`, `category_review_ref`, `urgency`, `urgency_review_ref` | Mã phản ánh giả danh, mã nguồn, mã tra cứu bản gốc, mã sự việc chuẩn hóa xuyên nguồn, tập dữ liệu, nội dung đã khử nhận dạng và các quyết định duyệt chủ đề, mức khẩn. |
| `pairs` | `left_id`, `right_id`, `duplicate`, `review_ref` | Hai mã phản ánh khác nhau, Boolean JSON và tham chiếu đến quyết định của người đã đối chiếu chính hai phản ánh này. |

- `category` nhận một trong 12 nhãn có sẵn từ bộ phân loại PhoBERT. Theo thứ tự đầu ra, các nhãn là `drainage_sewage`, `noise_disturbance`, `pollution_emissions`, `public_procedures`, `road_maintenance`, `security_order_disputes`, `sidewalk_encroachment`, `street_lighting`, `traffic_congestion_safety`, `traffic_signals`, `urban_trees`, `waste_management`. Mỗi nhãn cần quyết định phân loại của người duyệt trong `category_review_ref`.
- `urgency` nhận `low`, `normal`, `high`. Dùng JSON `null` cho từng nhãn chủ đề hoặc mức khẩn chưa xác nhận. Khi đó có thể bỏ tham chiếu duyệt của riêng nhãn đó. Người phụ trách ghi quy tắc ánh xạ nhãn gốc vào tài liệu nguồn.
- `duplicate=true` nghĩa là hai phản ánh về cùng sự việc. `false` nghĩa là người duyệt đã xác nhận hai sự việc khác nhau. Xác minh cả cặp âm. Một cặp hồ sơ ngẫu nhiên hoặc hai chủ đề giống nhau chưa xác lập nhãn. Chọn cặp âm khó từ cùng địa bàn/chủ đề nếu có kết luận nghiệp vụ.
- Lập nhóm sự việc xuyên nguồn **trước** khi chia `train`, `validation`, `test`. Hai phản ánh thuộc cùng sự việc phải có chung `incident_id`, kể cả lần gửi lại hay liên thông kênh. Nếu một vụ có nhiều mã nguồn, người duyệt hợp nhất nhóm trước khi chia. Giữ các bản biên tập, bản dịch và bản tóm tắt cùng vụ trong cùng nhóm.
- Mỗi hồ sơ nguồn xuất hiện một lần. Bộ kiểm tra từ chối nhóm sự việc hoặc văn bản chuẩn hóa xuất hiện ở nhiều tập, cặp lặp/đảo chiều, cặp xuyên tập và nhãn cặp mâu thuẫn với mã sự việc. Người duyệt kiểm tra thêm các bản diễn đạt lại mà đối sánh văn bản chính xác có thể bỏ sót.
- Tập train cần đủ 12 chủ đề và ba mức khẩn. Mỗi tập cần có nhãn của cả hai tác vụ phân loại, cặp đã duyệt trùng và cặp đã duyệt khác nhau. Ghi số mẫu thực tế. Kết quả từ ít nhóm là bằng chứng yếu về khả năng tổng quát.

### Dữ liệu PhoBERT cũ và manifest v1

Bộ 36.000 mẫu cũ do script tạo dữ liệu sinh ra, với `full_text`, `label_12` và `urgency`. Hai trường nhãn dùng được cho một thí nghiệm dữ liệu tổng hợp tách riêng. Bộ này thiếu phán quyết trùng/khác nhau của người duyệt và thiếu xuất xứ cần cho bộ thật. Trùng nhãn chủ đề hoặc mức khẩn không đủ để xác nhận cùng sự việc. Khi nâng manifest thật từ v1, bổ sung `category` theo biên bản từng hồ sơ, điền `category_review_ref` cho nhãn đã duyệt rồi đổi `schema_version` thành `2`. Chỉ chạy huấn luyện ba tác vụ sau khi đủ nhãn và cặp ở các tập.

## Chạy trên máy chủ

Từ gốc `opencity-ai`, lệnh sau chỉ kiểm tra manifest bằng thư viện chuẩn. Nếu chưa có quyền hoặc nhãn xác thực, dừng ở khâu thu thập.

```sh
python training/train_real_triage.py --manifest /private/reviewed.json --validate-only
```

Dùng môi trường Linux có PyTorch CUDA phù hợp driver NVIDIA, `safetensors`, cùng FastAPI, ONNX Runtime, NumPy và tokenizers của dịch vụ. Gói PyTorch trong môi trường phục vụ mặc định dùng CPU. Chuẩn bị trước thư mục E5 có `model.onnx` và `tokenizer.json` bằng `python -m scripts.fetch_embedding_model`. Trainer đối chiếu SHA-256 theo `app/core/model_assets.py` và chạy ngoại tuyến.

Khi máy chủ đã cấp một GPU, chạy lệnh này trong môi trường của job. Chọn đường dẫn đầu ra mới cho mỗi lượt. `cuda:0` là thiết bị đầu tiên nhìn thấy sau khi áp dụng `CUDA_VISIBLE_DEVICES`.

```sh
python training/train_real_triage.py --manifest /private/reviewed.json \
  --model-dir /cache/e5-small --output /private/runs/triage-001 \
  --epochs 10 --batch-size 16 --lr 0.001 --seed 2026 --gpu-memory-fraction 0.12 --tag houhackathon
```

Tùy chọn `--gpu-memory-fraction 0.12` giới hạn bộ cấp phát CUDA của PyTorch ở 12% dung lượng GPU hiển thị cho tiến trình. Lượt chạy lưu số byte cấp phát cao nhất vào `run.json`.

E5 đa ngôn ngữ đã khóa revision (MIT) mã hóa văn bản trên CPU một lần với tiền tố `query: `, tối đa 128 token, gộp trung bình có mặt nạ và chuẩn hóa L2. Trên một GPU CUDA, ba tác vụ dùng chung một lớp chiếu tuyến tính 128 chiều và GELU. Hai đầu phân loại dự đoán 12 chủ đề và ba mức khẩn. Đầu cặp nhận hiệu tuyệt đối và tích từng chiều của hai vector đã chiếu, nên đảo thứ tự hai hồ sơ cho cùng kết quả. Mỗi bước lấy một batch cho từng tác vụ, lấy trung bình ba cross-entropy với trọng số bằng nhau rồi cập nhật lớp chung và cả ba đầu bằng AdamW. Tác vụ ít ví dụ hơn được lấy lặp qua các lượt xáo trộn. GPU thiếu hoặc PyTorch chỉ có CPU sẽ báo lỗi trước khi mã hóa.

Lựa chọn epoch theo trung bình macro-F1 của ba tác vụ trên validation. Chỉ sau khi chốt epoch mới chấm test. `triage.safetensors` chứa trọng số lớp chiếu và ba đầu. `run.json` chứa cấu trúc, thứ tự nhãn, trọng số tác vụ, pin encoder, thông số, số mẫu và SHA-256 của manifest. `metrics.json` chứa accuracy, macro-F1, ma trận nhầm lẫn (hàng thực, cột dự đoán), precision/recall/F1 và support từng lớp cho mỗi tác vụ. Lớp vắng trong một tập vẫn xuất hiện với support 0 và F1 bằng 0. Các tệp xuất chỉ chứa trọng số và thông tin tổng hợp. Kết quả này là mô hình huấn luyện ngoại tuyến dùng để đánh giá trước khi tích hợp vào ứng dụng.
