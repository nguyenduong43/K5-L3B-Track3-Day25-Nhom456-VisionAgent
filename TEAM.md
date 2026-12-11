# TEAM — Lab 25 Vision Agent

- **Tên nhóm:** TODO (khớp `group_name` trong `submission/group_info.json`)
- **Level/lớp:** TODO (ghi đúng mã level/lớp do coach công bố, áp dụng cả L3 và L4)
- **Link repo nhóm:** TODO

> Thông tin thành viên ở đây phải khớp `submission/group_info.json` và mục 0 của `submission/report.md` (họ tên, MSSV, vai trò).
> Repo là public: chỉ ghi họ tên và MSSV, **không** ghi số điện thoại, email, địa chỉ.

# Thành viên

| STT | Họ và tên | MSSV | Vai trò | Đóng góp chính |
|---|---|---|---|---|
| 1 | Nguyễn Tùng Dương | 2A202603850 | Infra, Sweep & Stress Defense Lead | Host Colab T4/ngrok, `sweep.py` (`find_sweet_spot`), `prompts.py` (`DEFENDED_SYSTEM_PROMPT`), chạy `sweep`/`stress`, viết mục 3 & 6 của `report.md` |
| 2 | TODO | TODO | Data, Geometry & Probe Lead | TODO |
| 3 | Nguyễn Lâm Tùng | 2A202603854 | Core Pipeline, Overlay & QA Lead | `pipeline.py` (`enforce_consistency`), `overlay.py` (`norm1000_to_pixels`, `draw_overlay`), chạy `main`/`overlays`/`report`, kiểm tra trực quan overlay, viết mục 4, 7, 8 và QA tổng thể |

Nhóm 3 người: xoá dòng 4 ở đây, trong `submission/group_info.json` và trong mục 0 của `submission/report.md`. Chia phần Stress Test & QA cho 3 người và ghi rõ trong cột đóng góp.

Data & Probe Lead viết `src/lab25/geometry.py` (kể cả `wilson_ci`) và Bước 3. Core Pipeline Lead viết `enforce_consistency`, chạy main/overlay, và soạn mục 7 (ca chữ viết tay) của report. Stress Test & QA Lead viết `DEFENDED_SYSTEM_PROMPT` và các mục còn lại của report.

# Cá nhân

INDIVIDUAL — mỗi thành viên tự khai đóng góp và điều đã học.

Mỗi thành viên sao chép mục mẫu bên dưới, đổi tiêu đề thành họ tên không dấu và MSSV của mình, rồi **tự** điền.

## NguyenTungDuong-2A202603850

- Vai trò: Infra, Sweep & Stress Defense Lead (Thành viên 1)
- Phần đã làm (file / commit): `src/lab25/sweep.py` (`find_sweet_spot`), `src/lab25/prompts.py` (`DEFENDED_SYSTEM_PROMPT`), TODO: bổ sung commit hash và phần chạy Colab / `sweep` / `stress` / báo cáo mục 3 & 6
- Điều đã hiểu được: TODO (tự ghi điều bạn học được sau khi chạy xong Colab & stress test)
- Khó khăn và cách xử lý: TODO (tự ghi nếu gặp OOM, ngrok, injection...)

## NguyenLamTung-2A202603854

- Vai trò: Core Pipeline, Overlay & QA Lead (Thành viên 3)
- Phần đã làm (file / commit): Cài đặt `enforce_consistency` trong `src/lab25/pipeline.py`, `norm1000_to_pixels` và `draw_overlay` trong `src/lab25/overlay.py` (`dd4c845`); chạy `run_lab.py main`, `run_lab.py overlays`, kiểm tra trực quan ảnh overlay, phân tích ca chữ viết tay `inv_01` (`trace_id = e12644c56f264106`) và viết Mục 4, 7, 8 của `submission/report.md` (`37ffb6a`); kiểm thử `pytest tests/test_public.py` và rà soát QA tổng thể.
- Điều đã hiểu được: Hiểu rõ cách ép nhất quán đầu ra VLM (`enforce_consistency`) để ngăn lỗi schema/box ảo lọt qua pipeline quyết định; hiểu sự khác biệt giữa Decision Accuracy và Strict Joint Pass (`IoU@0.5`), đặc biệt là trường hợp model đọc đúng chữ viết tay (`465`) nhưng IoU thấp (`0.2879`) do lệch phạm vi khoanh (granularity) giữa nhãn trường `H.K. $ 465` và phần số viết tay; nắm quy trình phối hợp tuần tự với hash chain `raw_traces.jsonl`.
- Khó khăn và cách xử lý: Gặp lỗi endpoint ngrok đổi URL (`404 NotFound`) giữa chừng nên phải phối hợp đồng bộ lại nhánh với `main` trước khi chạy `main` để giữ liền mạch chuỗi hash trong `raw_traces.jsonl`; kiểm tra trực quan overlay `inv_01.png` để xác định đúng nguyên nhân gốc là lệch granularity chứ không phải lỗi OCR hay độ phân giải.

## HoVaTen-MSSV

- Vai trò:
- Phần đã làm (file / commit):
- Điều đã hiểu được:
- Khó khăn và cách xử lý:
