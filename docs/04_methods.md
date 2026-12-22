# Method plan (đã chốt phạm vi)
Phạm vi D014 gồm tám model. Trên nhánh M04, E01 tích hợp 6/8 adapter gồm POP, ItemCF, Content, UserCF, FP-Growth v2 và [EASE v1](methods/ease.md). EASE đã chạy pilot validation ML-1M và chờ review. FP-Growth đã merge qua PR #8. BPR-MF và LightGCN còn trong kế hoạch. Tất cả fit trên train và tune trên validation khi có hyperparameter cần chọn. Model tự tạo score cho candidates, không tự chia dữ liệu hoặc tự tính metric. Common input gồm positive user-item events >=4 và metadata. Nếu thực hiện extra explicit-rating setting, ghi riêng.
| ID | Cơ chế | Hyperparameter đề xuất | Rủi ro | Trạng thái adapter |
|---|---|---|---|---|
| pop | đếm positive interactions theo item | none, tie deterministic | non-personalized | Đã triển khai |
| itemcf | cosine giữa cột item binary, weighted support tùy variant | neighbors 20/50/100, shrinkage | sparse co-occurrence | Đã triển khai |
| content | multi-hot genres và user profile từ liked movies, cosine | none, genres và L2 cố định | ít metadata, cold user | Đã merge qua PR #7 |
| fpgrowth | Luật từ giỏ phim positive train, mỗi luật có một phim đích | Pilot dùng min_support 0.05, min_confidence 0.30, max_len 2 | Nhiều luật khi hạ ngưỡng, có thể thiếu đích hợp lệ | V2 đã chạy pilot, merge qua PR #8 |
| bpr | p_u dot q_i, pairwise logistic loss | dim 32/64/128, lr, reg | sampling, overfit | Kế hoạch |
| ease | closed-form item relation regularized | pilot λ = 500, dự kiến X01 100/500/1000 | O(I²) RAM, solve O(I³) | [v1 chờ review](methods/ease.md) |
| lightgcn | normalized bipartite adjacency, aggregate embeddings | layers 1–3, dim 32/64, lr, reg | sparse graph memory, popularity | Kế hoạch |
| usercf | cosine giữa hàng user binary, co-positive shrinkage, weighted sum | K=50, lambda=10, min support=1, block_size=256 (pilot) | dense user overlap, weak support, popularity bias | Đã triển khai |
Không xem dải trên là optimal; pilot xác nhận ngân sách và search grid.

## Most Popular
Score là count positives train, chỉ item đủ điều kiện; fallback cho user không có lịch sử nhưng phải ghi nhận fallback, không ém coverage.
## ItemCF
Từ X, S_ij = X_i dot X_j/(||X_i|| ||X_j||); zero norm -> zero. Diagonal 0. Score theo hàng X_u times S (top-neighbor truncation). Optional adjusted cosine dùng explicit ratings là thực nghiệm bổ sung.
## Content
Multi-hot 18 genres, mean genre vector từ positive train history và cosine similarity sau chuẩn hóa L2. Tái sử dụng `item_genres` và `user_genre_profiles` của D04. Score 0 hợp lệ được giữ, omit score khi cosine không xác định và dùng shared fallback. CPU, cấu hình cố định `features=["genres"]`. Xem [thiết kế và evidence Content-A/B/C/D](methods/content.md).
## FP-Growth
Mỗi user train đóng góp một giỏ gồm các phim có rating ≥ 4, mỗi phim xuất hiện một lần. Support chia cho toàn bộ số user train, kể cả giỏ rỗng. Với luật A → j, confidence bằng support(A ∪ {j}) / support(A). Mỗi phim ứng viên nhận confidence lớn nhất trong các luật có vế trái nằm trong giỏ của user. Lift bằng confidence / support({j}), chỉ dùng để giải thích.

Adapter bỏ qua phim thiếu tín hiệu. E01 xếp theo điểm giảm dần, hòa thì raw movie ID tăng dần, rồi bổ sung bằng POP nếu thiếu K. NoRuleRate đo tỷ lệ user eligible có 0 ứng viên được luật hỗ trợ trước khi cắt K và fallback. Xem [thiết kế, lưới X01 và bằng chứng M03](methods/fpgrowth.md).
## BPR-MF
s_ui = p_u^T q_i; loss = -log sigmoid(s_ui-s_uj) + L2. Negative j lấy từ catalog train chưa từng rating bởi u trong train; không đọc val/test để loại. Rating thấp không mặc định negative (variant riêng). Reference paper [R2].
## EASE
Với X là ma trận nhị phân positive train, đặt G = XᵀX + λI. EASE dùng Cholesky để giải từng khối cột của P = G⁻¹. Mỗi cột j có B_ij = −P_ij/P_jj khi i ≠ j và B_jj = 0. Điểm của user u là X_u B. Xem [đối chứng số học, RAM và pilot ML-1M](methods/ease.md).
## LightGCN
A từ positive train, symmetric degree normalization D^-1/2 A D^-1/2, E^(l+1)=A_norm E^l, final mean E^0..E^L. BPR chung, không self-loops mặc định; isolated nodes/fallback có policy. Sparse matmul, CPU smoke, GPU memory measurement. L=0 là đối chứng MF nếu implementation/loss tương đương.
## UserCF (M07, TV1)

So sánh neighborhood theo user với neighborhood theo item của ItemCF trên cùng positive train, candidates và metric để đánh giá chất lượng cá nhân hóa, coverage/novelty và chi phí (RQ1, RQ4). Các kết quả nghiên cứu về UserKNN và ItemKNN phụ thuộc dataset và protocol. [Anelli et al. (2022)](https://arxiv.org/abs/2203.01155)

Với X là positive CSR, d_u = số positive của user u, c_uv = số phim cả hai user cùng thích. Tính w_uv = c_uv / sqrt(d_u d_v) × c_uv / (c_uv + lambda) cho hai user khác nhau có c_uv > 0. Giữ tối đa K neighbor theo trọng số giảm dần và raw user ID tăng khi tie, xử lý tie cutoff bằng so sánh chính xác như thiết kế M07. Score phim bằng tổng trọng số của neighbor thích phim đó, omit key khi thiếu bằng chứng để D04 áp dụng fallback chung.

Thiết kế duyệt sơ bộ dùng CPU sparse CSR theo block 256, co-count int32, tính/chọn trọng số và cộng score float64, lưu similarity float32. K=50, lambda=10, minimum support=1 là default pilot. Chi tiết toán, provenance M03-A, audit M03-A.1, test và checkpoint ở [usercf.md](methods/usercf.md). Adapter đã qua kiểm chứng M07-B/C/D và được đăng ký runtime E01.

## Mỗi model cần một note
Tạo docs/methods/<id>.md với paper, công thức, pseudocode, tradeoff, tests, grid đã thống nhất, quyết định, hạn chế và hướng dẫn tái lập. Ghi reference implementation/version/license nếu sử dụng và kết quả pilot nếu có thực hiện pilot phù hợp và được ủy quyền. Không copy code vô danh. Theo [các giai đoạn phát triển](08_roles_and_roadmap.md#development-stages-for-remaining-model-adapters) và [quality gates](13_quality.md).
