# Tổng hợp khảo sát nguồn trên mạng (01/12/2026)

Hai subagent Sonnet tìm song song (A: cùng đề tài, B: cùng cấu trúc tiếng Việt); điều phối viên kiểm DOI qua Crossref và arXiv API: **cả 4 DOI và 2 mã arXiv đều có thật, tên bài khớp**. Chi tiết: `A_cung_de_tai.md`, `B_cung_cau_truc.md`.

## Cùng đề tài, cùng bộ Kaggle (đã kiểm Crossref)
| Nguồn | Điểm chính | Mức đọc |
|---|---|---|
| Phan N.K.P., Doan H.C., Luu T.H. (2025), *Deep learning for image classification of submersible pump impeller*, IJAAS 14(3):838–848, DOI 10.11591/ijaas.v14.i3.pp838-848 | Cùng bản 7.348 ảnh, cùng test 715. VGG16 sai 3, ResNet50 sai 2, CNN tự xây sai 17, ensemble sai 2. Có augmentation, chia train/val 80/20, 9 epoch, ImageNet; không nhắc ảnh trùng | Toàn văn |
| Somasundaram D. và cộng sự (2025), *Automated defect detection in submersible pump impellers using image classification*, IJEECS 40(2):1158–1166, DOI 10.11591/ijeecs.v40.i2.pp1158-1166 | Test 711/715 = 99,44% (trùng số của nhóm), CNN không mô tả cấu trúc; không nhắc ảnh trùng | Toàn văn |
| Sambandam S.G. và cộng sự (2023), IJAMT 124:3519–3532, DOI 10.1007/s00170-022-10386-x | MobileNetV2 cho cánh bơm chìm; theo tóm tắt thứ cấp là 4 lớp, augment ~12.000 ảnh → có thể khác bộ hai lớp | Chưa đọc được (Springer chặn) |
| Diep Q.B. (2025), *Identifying defective casting products using hierarchical defect recognition architecture*, Advances in Mechanical Engineering 17, DOI 10.1177/16878132251332681 | HiDraNet so với AlexNet, MobileNetV2, ResNet18…; 99,8% (từ tìm kiếm) | Chỉ metadata |
| Habibpour M. và cộng sự (2021), arXiv:2107.11643 | Bản 1.300 ảnh 512×512, đặc trưng VGG16/ResNet50… + SVM/MLP, ước lượng bất định | Toàn văn; khác phiên bản dữ liệu |
| Lal et al. (2022), arXiv:2208.04150 | Mạng nhẹ depthwise separable cho lỗi đúc; dataset chưa xác nhận | Đọc nông |

## Cùng cấu trúc (tiếng Việt)
Không tìm được báo cáo/đồ án 3 chương toàn văn về lỗi sản phẩm bằng CNN. Nguồn đọc được: đồ án ICTU 2026 (MobileNet OK/NG bao bì dược, chỉ 1 trang tóm tắt), TNU JST 2023 (VGG16 lá nhãn, toàn văn), Tạp chí ĐH Cần Thơ 2026 (mối hàn, toàn văn), HaUI 2022 (bánh lỗi, OpenCV), ĐH Hải Phòng 2024 và ĐH Sao Đỏ 2024 (chỉ tóm tắt).

## Rút ra cho báo cáo và bảo vệ
1. **Loại ảnh trùng bằng SHA-256 là điểm riêng:** không nguồn đọc được nào nhắc ảnh trùng/rò rỉ giữa train và test của bộ này.
2. **Kết quả học chuyển giao ngang mặt bằng:** MobileNetV2 sai 4/715, ResNet-18 sai 9; Phan 2025 sai 2–3 (VGG16, ResNet50, có augmentation, không lọc trùng); Somasundaram 2025 cũng 711/715.
3. **CNN baseline của nhóm yếu hơn CNN tự xây của Phan 2025** (37 so với 17 ảnh sai): khác kiến trúc, có/không augmentation, cách chia, chưa lọc trùng. Hội đồng có thể hỏi → cần câu trả lời sẵn.
4. **Trình bày:** báo cáo nhóm đủ hơn mọi nguồn đọc được (ma trận nhầm lẫn, ngưỡng, ảnh sai, hạn chế, demo, khai báo AI). Không nguồn nào ghi ngày truy cập TLTK; không nguồn nào đưa tên tệp/biến vào lời văn.
5. **Đề xuất (chờ người dùng quyết):** thêm Phan 2025 (và có thể Somasundaram 2025) vào TLTK, kèm 1 đoạn hoặc 1 bảng đối chiếu ở Chương 3 (như Bảng 3.8 bên ML đối chiếu với Prity 2024), ghi rõ khác biệt điều kiện (augmentation, cách chia, lọc trùng). Trước khi đưa vào phải có agent kiểm lại số liệu trên toàn văn bài.
