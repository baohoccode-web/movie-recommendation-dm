# EDA & data pipeline
Owner TV1; TV2 review split/metric; TV3 review graph mapping.

Evidence D02 (pending review): [báo cáo EDA MovieLens 1M](../reports/d02_ml1m.md). Khảo sát temporal split chỉ tạo partitions tạm trong RAM. Đặc tả split/feature và contract bên dưới cần được chốt tại D03 theo task hiện tại sau review nhóm.
1. Tải official archive vào data/raw/<dataset>/; checksum, extract an toàn; raw bất biến.
2. Parse schema: ratings(user_id:int64,item_id:int64,rating:float32,timestamp:int64); movies(item_id:int64,title:string,genres:list/string); metadata optional. Validate finite, range, duplicate key, foreign key, timestamp và encoding; ghi reject counts. Duplicate user-item xử lý deterministic: giữ earliest event làm first interaction cho primary hoặc latest-before-cutoff nếu variant, chốt sau EDA; không lấy future để quyết định train.
3. EDA: số ratings/users/items, sparsity/density, distribution rating/time/activity/movie popularity, genres, missing/duplicate, cohort cold, top support, user clustering exploratory từ train genre profiles (K-means, silhouette/interpretation).
4. Split đề xuất là global chronological cutoffs (80/10/10 percent events; timestamp ties cùng partition), primary warm user/item. Định nghĩa catalog chỉ item có interaction train; optional cold-item catalog riêng metadata có sẵn tại cutoff. Freeze cutoffs và partition checksum trước train. Nếu val/test không đủ warm cases thì chỉnh protocol sau pilot và log trước test.
5. Encode contiguous user/item indices fit train, store maps + raw IDs; val/test unknown flags; không silently drop. Feature transformations, graph, rule baskets, popularity fit train only. Test all prior observed items filter; nếu không retrain after val, val observations dùng filter tại test nhưng không làm training feature. Ghi rõ as-of policy.
6. Save schema + splits parquet/npz theo dataset/protocol version; manifest includes input SHA256, git commit, params, counts, cutoffs, seed, schema version. Dùng local cache, không commit data.
## Handoff
Common SplitBundle: train, validation, test, movie_catalog, index maps, positive threshold, protocol id, fingerprint. TV1 bàn giao fixture + schema + manifest + CLI; các model không tự split.
