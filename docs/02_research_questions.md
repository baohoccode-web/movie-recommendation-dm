# Problem definition & research questions
## Đặc tả bài toán đã khóa
Với user u, lịch sử trước cutoff H_u gồm (movie_id, rating, timestamp). Tập ứng viên C_u gồm phim có trong catalog đủ điều kiện tại cutoff, loại mọi phim đã rating trước cutoff (kể cả rating thấp). Trả danh sách tối đa K item khác nhau theo score giảm dần, tie-break movie_id tăng dần. Chưa rating không đồng nghĩa không thích hoặc chưa xem. Target offline là rating tương lai từ 4 trở lên, không phải mức độ hài lòng thực tế. Warm-start là scope chính; cold-start là phân tích riêng.
Mỗi model tạo score phù hợp, không yêu cầu score cùng thang; evaluator xếp hạng chung. Không trộn rating prediction RMSE với ranking metrics.

| RQ | Giả thuyết/giá trị | Thiết kế kiểm chứng |
|---|---|---|
| RQ1: Các họ phương pháp khác nhau về ranking quality thế nào? | Không giả định có winner tuyệt đối | NDCG@10 chính; Recall@10, Precision@10; cùng split và candidates |
| RQ2: Graph propagation có cải thiện so với MF? | LightGCN có thể hỗ trợ user sparse nhưng chưa chắc tốt hơn | BPR-MF vs LightGCN cùng embedding size/loss; ablation 0/1/2/3 layers |
| RQ3: Pattern và nội dung hỗ trợ gì khi ít dữ liệu? | Rule coverage, content cold item có giá trị bổ sung | Phân nhóm theo train activity; item popularity; cold-item riêng nếu đủ dữ liệu |
| RQ4: Accuracy đánh đổi với novelty, coverage, cost thế nào? | Model phổ biến có thể có bias | Catalog coverage, novelty, RAM/VRAM, wall time |
| RQ5: Khả năng mở rộng sang 20M? | Bộ nhớ EASE có thể trở thành bottleneck | Chọn 2–3 model sau 1M, retrain độc lập, cùng nguyên tắc protocol |
Bảng trên ghi các câu hỏi và giả thuyết nghiên cứu ban đầu. RQ5 đã hoãn; depth ablation được thực hiện ở L=1/2/3 trên validation, không đánh giá cold-start. Xem [X02](x02_research_analysis.md) để biết kết quả và giới hạn đã xác minh. Không điều chỉnh giả thuyết bằng test. Báo cáo cả kết quả âm, missing cohort, khoảng tin cậy nếu phù hợp.
