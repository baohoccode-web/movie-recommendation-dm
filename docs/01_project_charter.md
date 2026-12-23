# Đề tài và phạm vi
Tên Việt: Khai phá dữ liệu và xây dựng hệ thống gợi ý phim cá nhân hóa dựa trên lịch sử đánh giá.
Tên Anh: Personalized Top-K Movie Recommendation: A Comparative Data Mining Study.

## Mục tiêu
- Khảo sát kiến thức CRISP-DM, data understanding, preprocessing, similarity, pattern mining, recommendation và phân cụm.
- Đối chiếu bảy phương pháp với Most Popular trên MovieLens 1M, đo quality, coverage, chi phí (tám model theo quyết định D014).
- Tự triển khai phần cốt lõi, kiểm chứng bằng fixture/reference implementation, ghi lại sử dụng AI.
- Demo local bằng Streamlit: lịch sử rating, Top-K, model comparison, giải thích phù hợp với từng phương pháp.
- Mở rộng 20M sau khi hoàn thành 1M; không gộp ID, không lấy 20M thay benchmark chính.

## Phạm vi
Phạm vi đã duyệt gồm Most Popular, ItemCF, Content, FP-Growth, BPR-MF, EASE, LightGCN và UserCF. Quyết định D014 bổ sung UserCF vào bảy model ban đầu của D002, giữ nguyên các phương pháp và phân công hiện có. UserCF thuộc M07 (TV1), FP-Growth thuộc M03 (TV2). Trên nhánh M04, E01 tích hợp 6/8 adapter gồm POP, ItemCF, Content, UserCF, FP-Growth v2 và [EASE v1](methods/ease.md). EASE đã chạy pilot validation ML-1M và chờ review. FP-Growth đã merge qua PR #8. BPR-MF và LightGCN còn trong kế hoạch.

UserCF đối chiếu với ItemCF để khảo sát ảnh hưởng của neighborhood theo user và theo item tới ranking, coverage, novelty và chi phí. Hai phương pháp sử dụng cùng positive train và giao thức đánh giá.

Clustering hỗ trợ phân tích user profile ngoài danh sách recommender. Hybrid là stretch goal và cần quyết định riêng.
Không làm: dự đoán thời lượng xem, scraping phim, production/cloud service, claims về actual watch time, bắt buộc đạt SOTA.

## Deliverables
Bộ dữ liệu xử lý có manifest; code/train/config/evaluator/test; bảng kết quả và phân tích lỗi; demo; báo cáo khoa học và hướng dẫn tái lập. Không giả định phương pháp mới thắng. Thành công là quy trình có thể tái lập và đánh giá công bằng, không phải một mức NDCG tự đặt.
