# Meta-prompt: đồng bộ báo cáo DL theo khuôn đã chốt ở báo cáo ML (01/12/2026)

Đầu vào: `bao_cao/baocaocodong_v4.docx` (commit `f194789`, 60 trang Ả Rập; phần nội dung Ch.1 → KẾT LUẬN 57 trang, TLTK 17 mục).
Nguồn quy ước: vault `D:\TrueBrain\10-projects\crop-recommendation\` (log 29/11–01/12, `notes/ban-giao-2026-12-01.md`) và bộ nhớ dự án (`quy-uoc-bao-cao`, `luon-dung-subagent`).
Thư mục làm việc: `report_work/dong_bo_ml_20261201/`. Sao lưu trước mỗi đợt; kiểm Word đóng trước khi chép vào `bao_cao/`.

## Người dùng đã duyệt (01/12)
- TLTK: bỏ "truy cập ngày" (7 mục); đánh số lại theo thứ tự trích lần đầu, sửa mọi [n]; link vẫn bấm được nhưng chữ đen, không gạch chân.
- Lời cảm ơn chỉ cảm ơn GVHD (bỏ đoạn Khoa CNTT/quý thầy cô và câu "khó tránh khỏi thiếu sót"), ký Nông Hữu Thịnh, ngày để trống.
- Phụ lục: giữ phần link Google Drive, thêm **Phụ lục B. Khai báo sử dụng công cụ AI** với Bảng B.1 (Công cụ | Phạm vi sử dụng | Phần do nhóm thực hiện và kiểm chứng). AI là công cụ hỗ trợ; nhóm quyết định, tự chạy, kiểm chứng, chịu trách nhiệm. Phần Drive thành "Phụ lục A".
- Số trang: đẹp nhất 60, chấp nhận 57–59 cho phần nội dung; ưu tiên nội dung và hình thức hoàn thiện, không độn trang.

## Kế hoạch và phân vai
| Đợt | Việc | Ai làm (model, lý do) |
|---|---|---|
| 1 | TLTK (ngày, thứ tự, màu link), Lời cảm ơn, Phụ lục A/B, bảng viết tắt rút gọn theo số lần dùng | Session chính bằng script: thao tác máy móc, kiểm được bằng đếm |
| 1b | Soạn nội dung Bảng B.1 | Session chính soạn theo mẫu ML; Opus kiểm ở đợt 3 |
| 2 | Rà văn phong Mở đầu → KẾT LUẬN: rào đón, phủ định thừa, giọng AI, "Vì vậy" lặp, "có thể" thừa; Mở đầu 1 trang, không nêu kết quả | 2 subagent **Opus** (biên tập viên học thuật, chỉ đọc, chia đôi văn bản, trả danh sách câu cũ → mới); session chính duyệt, áp bằng script, kiểm số không đổi |
| 3a | Kiểm script: đánh số hình/bảng/công thức, mọi dẫn chiếu, mục lục và danh mục, trích dẫn [1]–[17] đúng thứ tự, viết tắt | Session chính |
| 3b | Kiểm in từ ảnh trang: trang trống, khoảng trắng lớn, hình/bảng vỡ, chữ nhỏ trong hình, TLTK căn đều | 1 subagent **Sonnet** (QA in ấn, chỉ đọc) |
| 3c | Phản biện cuối theo yêu cầu của môn DL: `yeucau.docx` (yêu cầu GV Học sâu: cấu trúc, phân công 8 nhiệm vụ/3–5 việc mỗi người, Ch.1–3, chương trình hoàn thiện) + mẫu và hướng dẫn ICTU (`Huong_dan_su_dung_mau_DA_KLTN_ICTU.pdf`, `Template_DA_KLTN_ICTU/`) + yêu cầu duyệt in đã chốt; soát Bảng B.1. **Không dùng `tieuchicham.docx`**: tệp này là tiêu chí của GVHD môn ML, không có trong thư mục DL. Kết quả chỉ để tham khảo, không quy ra điểm | 1 subagent **Opus** (giảng viên phản biện, chỉ đọc) |
| 4 | Đồng bộ README, `TAI_LIEU_BAO_VE.md/.pdf` (số TLTK, số trang), commit, TrueBrain | Session chính |

## Ghi chú kỹ thuật
- Đánh số lại TLTK: lập bảng ánh xạ cũ → mới từ lần trích đầu trong thân bài (kể cả cụm [10, 11]); sắp lại đoạn trong danh mục; giữ hyperlink và ZWSP.
- Render Word: COM viết thẳng trong PowerShell `Start-Job`, `UpdatePageNumbers()` cho mục lục.
- Tên tệp ảnh (`cast_def_0_150.jpeg`), nhãn thư mục (`def_front`) giữ trong lời văn vì là định danh dữ liệu.
