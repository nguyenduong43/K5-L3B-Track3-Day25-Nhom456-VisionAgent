# TEAM — Lab 25 Vision Agent

- **Tên nhóm:** Nhom456
- **Level/lớp:** K5-L3B
- **Link repo nhóm:** https://github.com/nguyenduong43/K5-L3B-Track3-Day25-Nhom456-VisionAgent

> Thông tin thành viên ở đây phải khớp `submission/group_info.json` và mục 0 của `submission/report.md` (họ tên, MSSV, vai trò).
> Repo là public: chỉ ghi họ tên và MSSV, **không** ghi số điện thoại, email, địa chỉ.

# Thành viên

| STT | Họ và tên | MSSV | Vai trò | Đóng góp chính |
|---|---|---|---|---|
| 1 | Nguyễn Tùng Dương | 2A202603850 | Infra, Sweep & Stress Defense Lead | Host Colab T4/ngrok, `sweep.py` (`find_sweet_spot`), `prompts.py` (`DEFENDED_SYSTEM_PROMPT`), chạy `sweep`/`stress`, viết mục 3 & 6 của `report.md` |
| 2 | Đỗ Duy Tùng | 2A202603844 | Data, Geometry & Probe Lead | Chuẩn bị 13 ảnh BYOD & che PII, `gold.jsonl`, `geometry.py`, `probe.py`, `converter.py`, chạy `probe`, viết mục 1 & 2 của `report.md` |
| 3 | Nguyễn Lâm Tùng | 2A202603854 | Core Pipeline, Overlay & QA Lead | `pipeline.py` (`enforce_consistency`), `overlay.py` (`norm1000_to_pixels`, `draw_overlay`), chạy `main`/`overlays`/`report`, kiểm tra trực quan overlay, viết mục 4, 7, 8 và QA tổng thể |

Nhóm 3 người: xoá dòng 4 ở đây, trong `submission/group_info.json` và trong mục 0 của `submission/report.md`. Chia phần Stress Test & QA cho 3 người và ghi rõ trong cột đóng góp.

Data & Probe Lead viết `src/lab25/geometry.py` (kể cả `wilson_ci`) và Bước 3. Core Pipeline Lead viết `enforce_consistency`, chạy main/overlay, và soạn mục 7 (ca chữ viết tay) của report. Stress Test & QA Lead viết `DEFENDED_SYSTEM_PROMPT` và các mục còn lại của report.

# Cá nhân

INDIVIDUAL — mỗi thành viên tự khai đóng góp và điều đã học.

Mỗi thành viên sao chép mục mẫu bên dưới, đổi tiêu đề thành họ tên không dấu và MSSV của mình, rồi **tự** điền.

## NguyenTungDuong-2A202603850

- Vai trò: Infra, Sweep & Stress Defense Lead (Thành viên 1)
- Phần đã làm (file / commit): Host `Qwen/Qwen3-VL-4B-Instruct` trên Colab T4 qua ngrok; cài đặt `find_sweet_spot` trong `src/lab25/sweep.py` và `DEFENDED_SYSTEM_PROMPT` (Zero-Trust) trong `src/lab25/prompts.py`; chạy `run_lab.py sweep` (`b42cd9e`), `run_lab.py stress`, `run_lab.py overlays`, `run_lab.py report`; viết Mục 3, 5, 6 của `submission/report.md` và tổng hợp thông tin nhóm.
- Điều đã hiểu được: Hiểu rõ cách host VLM 4-bit trên Colab T4 với ngrok, quan hệ giữa `max_pixels` / `visual_tokens` / latency / VRAM và hiện tượng grounding không đơn điệu theo độ phân giải; hiểu cách phòng thủ prompt injection qua ảnh bằng Zero-Trust prompt kết hợp lớp dò injection riêng (`aux_trace_ids`) và ép nhất quán `enforce_consistency`.
- Khó khăn và cách xử lý: Bị mất mạng và hết phiên tunnel ngrok (`404 NotFoundError`) nên phải chạy lại Colab, cập nhật `VLM_BASE_URL` / `VLM_API_KEY` mới cho cả nhóm và kiểm tra `ping` trước khi chạy tiếp `sweep` / `stress` để giữ nguyên vẹn chuỗi hash `raw_traces.jsonl`.

## NguyenLamTung-2A202603854

- Vai trò: Core Pipeline, Overlay & QA Lead (Thành viên 3)
- Phần đã làm (file / commit): Cài đặt `enforce_consistency` trong `src/lab25/pipeline.py`, `norm1000_to_pixels` và `draw_overlay` trong `src/lab25/overlay.py` (`dd4c845`); chạy `run_lab.py main`, `run_lab.py overlays`, kiểm tra trực quan ảnh overlay, phân tích ca chữ viết tay `inv_01` (`trace_id = e12644c56f264106`) và viết Mục 4, 7, 8 của `submission/report.md` (`37ffb6a`); kiểm thử `pytest tests/test_public.py` và rà soát QA tổng thể.
- Điều đã hiểu được: Hiểu rõ cách ép nhất quán đầu ra VLM (`enforce_consistency`) để ngăn lỗi schema/box ảo lọt qua pipeline quyết định; hiểu sự khác biệt giữa Decision Accuracy và Strict Joint Pass (`IoU@0.5`), đặc biệt là trường hợp model đọc đúng chữ viết tay (`465`) nhưng IoU thấp (`0.2879`) do lệch phạm vi khoanh (granularity) giữa nhãn trường `H.K. $ 465` và phần số viết tay; nắm quy trình phối hợp tuần tự với hash chain `raw_traces.jsonl`.
- Khó khăn và cách xử lý: Gặp lỗi endpoint ngrok đổi URL (`404 NotFound`) giữa chừng nên phải phối hợp đồng bộ lại nhánh với `main` trước khi chạy `main` để giữ liền mạch chuỗi hash trong `raw_traces.jsonl`; kiểm tra trực quan overlay `inv_01.png` để xác định đúng nguyên nhân gốc là lệch granularity chứ không phải lỗi OCR hay độ phân giải.

## DoDuyTung-2A202603844

- Vai trò: Data, Geometry & Probe Lead (Thành viên 2)
- Phần đã làm (file / commit): Cài đặt `iou`, `box_errors`, `prediction_errors`, `wilson_ci` trong `src/lab25/geometry.py` (`a12d56d`), `convert_with` & `infer_convention` trong `src/lab25/probe.py` (`6288e20`), `to_standard_box` trong `submission/converter.py` (`572ed6e`); chuẩn bị 13 ảnh BYOD, gán nhãn `submission/gold.jsonl`, chạy `run_lab.py probe` (`1718187`) và viết Mục 1 & 2 của `submission/report.md`.
- Điều đã hiểu được: Hiểu vì sao phải đo thực tế quy ước toạ độ của VLM qua bước `probe` (`norm1000`, `xyxy`, `mean_iou = 0.4227`) thay vì đoán theo tài liệu, cũng như tầm quan trọng của `box_errors` (ràng buộc kiểu số không phải `bool`/`NaN` và diện tích trong `(0.002, 0.90)`), khoảng tin cậy Wilson CI khi `N = 3`, và nguyên tắc vệ sinh dữ liệu BYOD (che PII, xoá EXIF/GPS trước khi gán `gold.jsonl` để không đổi SHA-256).
- Khó khăn và cách xử lý: Gán nhãn thủ công 10 gold box cho đúng vùng bằng chứng (tránh khoanh tờ note tấn công ở `injection` và khoanh đúng trường số tiền ở `invoice`) dễ bị lệch pixel nếu thao tác vội; đã khắc phục bằng cách kiểm tra trực quan từng ảnh đã chuẩn hoá sau `prepare_images.py`, đối chiếu lại `gold.jsonl` bằng `run_lab.py check` và giữ luồng commit tuần tự để bảo toàn hash chain `raw_traces.jsonl`.
