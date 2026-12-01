# Prompt đợt 5 (01/12/2026): rà văn phong toàn báo cáo và bố cục hình/bảng

Thư mục làm việc: `report_work/dong_bo_ml_20261201/dot5/`. Bản gốc: `v16b.docx` (= `bao_cao/baocaocodong_v4.docx`, 60 trang Ả Rập).

## Quy tắc chung cho mọi agent biên tập

- Văn phong khẳng định. Bỏ câu rào đón ("có thể", "có phần", "khá", "tương đối", "chỉ mang tính"… khi kết quả đã rõ), phủ định thừa kiểu AI ("không phải A mà là B", "X không tự Y", "chưa đủ để…"), câu khuôn mẫu, từ sáo, liên từ lặp ("Vì vậy", "Do đó").
- Giữ phủ định nêu kết quả âm tính hoặc giới hạn thật (ví dụ: "mô hình không định vị lỗi", "chưa tách riêng đóng góp của từng yếu tố"). Giữ "có thể" khi nói khả năng thật (một tầng có thể có nhiều kênh) chứ không phải rào đón.
- Không đổi số liệu, ký hiệu, trích dẫn [n], tên mô hình, thuật ngữ đã thống nhất. Không thêm thông tin mới ngoài văn bản.
- Tổng độ dài sau sửa không vượt bản gốc (báo cáo phải giữ 60 trang, chấp nhận 57–59).
- Định dạng đề xuất (JSON, mảng): `{"pid": 1349, "old": "chuỗi con chính xác, xuất hiện đúng 1 lần trong đoạn", "new": "...", "loai": "rao_don|phu_dinh|giong_AI|lap_tu|khac", "ly_do": "ngắn"}`. Đoạn chèn mới: `{"chen_truoc": "Bảng 2.3", "new": "câu dẫn", "loai": "cau_dan", "ly_do": "..."}` (chèn một đoạn thường ngay trước khối hình/bảng đó).

## Agent A (Opus): Mở đầu, Chương 1, Kết luận, Phụ lục
Đọc `mo_dau.txt`, `ch1.txt`, `ket_luan.txt`, `phu_luc.txt`. Ghi `de_xuat_A.json`. Chương 1 sửa nhẹ: chỉ câu vi phạm rõ.

## Agent B (Opus): Chương 2–3 (soát lần hai) và câu dẫn giữa hình/bảng liền nhau
Đọc `ch2.txt`, `ch3.txt` (đã rà một lần ở đợt 2). Soát câu còn sót; đề xuất câu dẫn cho các chỗ hình/bảng đứng liền nhau. Ghi `de_xuat_B.json`.

## Agent C (Sonnet): kiểm in từ ảnh trang
Xem `anh/t-12.png` … `anh/t-71.png` (tờ 12 = trang 1). Chỉ đọc. Báo khoảng cách hình–chú thích–bảng, khối dính nhau, trang trắng, bảng/hình tách trang, chú thích mồ côi.

## Kiểm tra cuối trước in (01/12/2026, `report_work/kiem_cuoi_20261201/`)
- Script `kiem_cuoi.py`: đánh số hình/bảng/công thức, danh mục và mục lục khớp thân bài, dẫn chiếu hình/bảng/mục, TLTK được trích đủ và theo thứ tự trích lần đầu, không ngày truy cập, viết tắt được dùng.
- Agent Opus "biên tập viên lượt cuối": tìm câu thừa/không ý nghĩa, rào đón, phủ định thừa, giọng AI trên toàn báo cáo → `de_xuat_bien_tap.json` (định dạng pid/old/new/loai/ly_do; độ dài sau sửa ≤ bản gốc).
- Agent Opus "giảng viên phản biện": đối chiếu `yeucau.txt` + hướng dẫn mẫu ICTU; câu khẳng định thiếu [n], nguồn trích không khớp, số liệu lệch giữa các phần, Lời cảm ơn (chỉ GVHD), Bảng B.1; không chấm điểm → `phan_bien.json`.
- Sau khi áp: Sonnet kiểm in ảnh trang bản cuối.
