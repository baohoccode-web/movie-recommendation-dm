# Đề tài và phạm vi
Tên Việt: Khai phá dữ liệu và xây dựng hệ thống gợi ý phim cá nhân hóa dựa trên lịch sử đánh giá.
Tên Anh: Personalized Top-K Movie Recommendation: A Comparative Data Mining Study.

## Mục tiêu
- Khảo sát kiến thức CRISP-DM, data understanding, preprocessing, similarity, pattern mining, recommendation và phân cụm.
- Đối chiếu bảy phương pháp với Most Popular trên MovieLens 1M, đo quality, coverage, chi phí (tám model theo quyết định D014).
- Tự triển khai phần cốt lõi, kiểm chứng bằng fixture/reference implementation, ghi lại sử dụng AI.
- Demo local bằng Streamlit: lịch sử rating, Top-K, model comparison, giải thích phù hợp với từng phương pháp.
- MovieLens 20M là hướng mở rộng đã hoãn, nằm ngoài release 1M; không gộp ID hoặc thay benchmark chính.

## Phạm vi
Phạm vi đã duyệt gồm Most Popular, ItemCF, Content, FP-Growth, BPR-MF, EASE, LightGCN và UserCF. Quyết định D014 bổ sung UserCF vào bảy model ban đầu của D002, giữ nguyên các phương pháp và phân công hiện có. Xem [Roadmap](08_roles_and_roadmap.md) cho nhiệm vụ và tình trạng triển khai.

UserCF đối chiếu với ItemCF để khảo sát ảnh hưởng của neighborhood theo user và theo item tới ranking, coverage, novelty và chi phí. Hai phương pháp sử dụng cùng positive train và giao thức đánh giá.

Clustering và hybrid là hướng mở rộng, không phải phương pháp thứ chín trong benchmark. Release này phân tích cohort theo hoạt động người dùng; xem [X02](x02_research_analysis.md) cho phạm vi đã thực hiện.
Không làm: dự đoán thời lượng xem, scraping phim, production/cloud service, claims về actual watch time, bắt buộc đạt SOTA.

## Sản phẩm bàn giao
Bộ dữ liệu xử lý có manifest; code/train/config/evaluator/test; bảng kết quả và phân tích lỗi; demo; báo cáo khoa học và hướng dẫn tái lập. Không giả định phương pháp mới thắng. Thành công là quy trình có thể tái lập và đánh giá công bằng, không phải một mức NDCG tự đặt.
