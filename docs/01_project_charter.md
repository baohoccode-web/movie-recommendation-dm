# Đề tài và phạm vi
Tên Việt: Khai phá dữ liệu và xây dựng hệ thống gợi ý phim cá nhân hóa dựa trên lịch sử đánh giá.
Tên Anh: Personalized Top-K Movie Recommendation: A Comparative Data Mining Study.

## Mục tiêu
- Khảo sát kiến thức CRISP-DM, data understanding, preprocessing, similarity, pattern mining, recommendation và phân cụm.
- Đối chiếu sáu phương pháp trên MovieLens 1M, đo quality, coverage, chi phí.
- Tự triển khai phần cốt lõi, kiểm chứng bằng fixture/reference implementation, ghi lại sử dụng AI.
- Demo local bằng Streamlit: lịch sử rating, Top-K, model comparison, giải thích phù hợp với từng phương pháp.
- Mở rộng 20M sau khi hoàn thành 1M; không gộp ID, không lấy 20M thay benchmark chính.

## Phạm vi
Bắt buộc: Most Popular; ItemCF; Content; FP-Growth; BPR-MF; EASE; LightGCN.
Bổ trợ: clustering để hiểu user profile, không là model thứ tám. Hybrid mới là stretch goal và cần quyết định riêng.
Không làm: dự đoán thời lượng xem, scraping phim, production/cloud service, claims về actual watch time, bắt buộc đạt SOTA.

## Deliverables
Bộ dữ liệu xử lý có manifest; code/train/config/evaluator/test; bảng kết quả và phân tích lỗi; demo; báo cáo khoa học và hướng dẫn tái lập. Không giả định phương pháp mới thắng. Thành công là quy trình có thể tái lập và đánh giá công bằng, không phải một mức NDCG tự đặt.
