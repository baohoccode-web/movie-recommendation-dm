# Method plan (đã chốt phạm vi)
Phạm vi D014 gồm tám model. Xem [Roadmap](08_roles_and_roadmap.md) cho phân công và trạng thái adapter. Tất cả fit trên train và tune trên validation khi có hyperparameter cần chọn. Model tự tạo score cho candidates, không tự chia dữ liệu hoặc tự tính metric. Common input gồm positive user-item events >=4 và metadata. Nếu thực hiện extra explicit-rating setting, ghi riêng.
| ID | Cơ chế | Hyperparameter đề xuất / method note | Rủi ro |
|---|---|---|---|
| pop | đếm positive interactions theo item | none, tie deterministic · [POP](methods/pop.md) | non-personalized |
| itemcf | cosine giữa cột item binary, co-positive shrinkage, weighted sum | neighbors 20/50/100, shrinkage · [ItemCF](methods/itemcf.md) | sparse co-occurrence |
| content | multi-hot genres và user profile từ liked movies, cosine | none, genres và L2 cố định · [Content](methods/content.md) | ít metadata, cold user |
| fpgrowth | user basket từ unique liked movies, rules A -> item | min_support 0.01/0.02/0.05 (pilot), confidence, max_len 2/3 | rule explosion, no match |
| bpr | p_u dot q_i, pairwise logistic loss | dim 32/64/128, lr, reg | sampling, overfit |
| ease | closed-form item relation regularized | lambda 100/500/1000 (pilot) | O(I²) RAM, solve O(I³) |
| lightgcn | normalized bipartite adjacency, aggregate embeddings | layers 1–3, dim 32/64, lr, reg | sparse graph memory, popularity |
| usercf | cosine giữa hàng user binary, co-positive shrinkage, weighted sum | [UserCF](methods/usercf.md) | dense user overlap, weak support, popularity bias |
Không xem dải trên là optimal; pilot xác nhận ngân sách và search grid.

## Most Popular
Score là count positives train, gồm count 0 hợp lệ trong train catalog. Xem [POP](methods/pop.md) và [fallback D04](15_shared_data_contract.md).
## ItemCF
Binary cosine với co-positive shrinkage, giữ Top-L theo hàng phim nguồn và cộng trọng số từ positive history. Công thức, tie-breaking và pilot defaults ở [ItemCF](methods/itemcf.md). Optional adjusted cosine dùng explicit ratings là thực nghiệm bổ sung.
## Content
Multi-hot 18 genres, mean genre vector từ positive train history và cosine similarity sau chuẩn hóa L2. Tái sử dụng `item_genres` và `user_genre_profiles` của D04. Score 0 hợp lệ được giữ, omit score khi cosine không xác định và dùng shared fallback. CPU, cấu hình cố định `features=["genres"]`. Xem [thiết kế và evidence Content-A/B/C/D](methods/content.md).
## FP-Growth
Transaction = một user, mỗi phim liked xuất hiện một lần. Mint support trên train users. Confidence = support(A∪B)/support(A); lift = confidence/support(B). RHS single item; score rule max confidence (đề xuất), tie bằng lift, deterministic. Giới hạn max_len và memory/time, log số luật; report raw no-rule user rate, fallback pop nếu thiếu K, báo cáo cả fallback.
## BPR-MF
s_ui = p_u^T q_i; loss = -log sigmoid(s_ui-s_uj) + L2. Negative j lấy từ catalog train chưa từng rating bởi u trong train; không đọc val/test để loại. Rating thấp không mặc định negative (variant riêng). Reference paper [R2].
## EASE
X binary CSR, G = XᵀX + lambda I; P = inverse(G) (dùng solve phù hợp), B_ij = -P_ij/P_jj cho i != j, B_jj=0. score X_u B. Kiểm thử diagonal và numerical agreement; không tạo 20M dense bất chấp RAM.
## LightGCN
A từ positive train, symmetric degree normalization D^-1/2 A D^-1/2, E^(l+1)=A_norm E^l, final mean E^0..E^L. BPR chung, không self-loops mặc định; isolated nodes/fallback có policy. Sparse matmul, CPU smoke, GPU memory measurement. L=0 là đối chứng MF nếu implementation/loss tương đương.
## UserCF (M07, TV1)

So sánh neighborhood theo user với neighborhood theo item của ItemCF trên cùng positive train, candidates và metric để đánh giá chất lượng cá nhân hóa, coverage/novelty và chi phí (RQ1, RQ4). Binary cosine với co-positive shrinkage, giữ Top-K theo query user và cộng trọng số của neighbor thích phim. Chi tiết công thức, tie-breaking, pilot defaults và evidence nghiên cứu/triển khai tại [UserCF](methods/usercf.md).

## Mỗi model cần một note
Xem [yêu cầu method note](methods/README.md), [các giai đoạn phát triển](08_roles_and_roadmap.md#development-stages-for-remaining-model-adapters) và [quality gates](13_quality.md).
