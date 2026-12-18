# Method plan (đã chốt phạm vi)
Đây là thiết kế nghiên cứu, chưa có implementation hay kết quả. Tất cả fit trên train; tune val. Model tự tạo score cho candidates, không tự chia dữ liệu hoặc tự tính metric. Common input: positive user-item events >=4 (đề xuất), metadata; extra explicit-rating setting nếu làm ghi riêng và không nhập nhằng.
| ID | Cơ chế | Hyperparameter đề xuất | Rủi ro |
|---|---|---|---|
| pop | đếm positive interactions theo item | none, tie deterministic | non-personalized |
| itemcf | cosine giữa cột item binary; weighted support tùy variant | neighbors 20/50/100, shrinkage | sparse co-occurrence |
| content | multi-hot genres và user profile từ liked movies, cosine | normalize, recency optional | ít metadata; cold user |
| fpgrowth | user basket từ unique liked movies, rules A -> item | min_support 0.01/0.02/0.05 (pilot), confidence, max_len 2/3 | rule explosion, no match |
| bpr | p_u dot q_i; pairwise logistic loss | dim 32/64/128, lr, reg | sampling, overfit |
| ease | closed-form item relation regularized | lambda 100/500/1000 (pilot) | O(I²) RAM, solve O(I³) |
| lightgcn | normalized bipartite adjacency, aggregate embeddings | layers 1–3, dim 32/64, lr, reg | sparse graph memory, popularity |
Không xem dải trên là optimal; pilot xác nhận ngân sách và search grid.

## Most Popular
Score là count positives train, chỉ item đủ điều kiện; fallback cho user không có lịch sử nhưng phải ghi nhận fallback, không ém coverage.
## ItemCF
Từ X, S_ij = X_i dot X_j/(||X_i|| ||X_j||); zero norm -> zero. Diagonal 0. Score theo hàng X_u times S (top-neighbor truncation). Optional adjusted cosine dùng explicit ratings là thực nghiệm bổ sung.
## Content
Multi-hot genres, tùy năm/title nếu kế hoạch feature được khóa. Mean genre vector từ positive history; similarity cosine. Không lấy future ratings/tags. Báo cáo hạn chế nội dung nông.
## FP-Growth
Transaction = một user, mỗi phim liked xuất hiện một lần. Mint support trên train users. Confidence = support(A∪B)/support(A); lift = confidence/support(B). RHS single item; score rule max confidence (đề xuất), tie bằng lift, deterministic. Giới hạn max_len và memory/time, log số luật; report raw no-rule user rate, fallback pop nếu thiếu K, báo cáo cả fallback.
## BPR-MF
s_ui = p_u^T q_i; loss = -log sigmoid(s_ui-s_uj) + L2. Negative j lấy từ catalog train chưa từng rating bởi u trong train; không đọc val/test để loại. Rating thấp không mặc định negative (variant riêng). Reference paper [R2].
## EASE
X binary CSR, G = XᵀX + lambda I; P = inverse(G) (dùng solve phù hợp), B_ij = -P_ij/P_jj cho i != j, B_jj=0. score X_u B. Kiểm thử diagonal và numerical agreement; không tạo 20M dense bất chấp RAM.
## LightGCN
A từ positive train, symmetric degree normalization D^-1/2 A D^-1/2, E^(l+1)=A_norm E^l, final mean E^0..E^L. BPR chung, không self-loops mặc định; isolated nodes/fallback có policy. Sparse matmul, CPU smoke, GPU memory measurement. L=0 là đối chứng MF nếu implementation/loss tương đương.
## Mỗi model cần một note
Tạo docs/methods/<id>.md với paper, công thức, pseudocode, tradeoff, reference implementation/version/license, tests, grid, kết quả pilot và quyết định. Không copy code vô danh.
