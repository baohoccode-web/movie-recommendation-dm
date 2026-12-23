# EDA & data pipeline
Owner TV1; TV2 review split/metric; TV3 review graph mapping.

Evidence: [D02 EDA](../reports/d02_ml1m.md) và [final protocol readiness](../reports/d02_protocol_readiness.md), TV1 đã chấp thuận design D03. Interface và scoring theo [D04 contract](15_shared_data_contract.md).
1. Tải official archive vào data/raw/<dataset>/; checksum, extract an toàn; raw bất biến.
2. Parse schema: ratings(user_id:int64,item_id:int64,rating:float32,timestamp:int64); movies(item_id:int64,title:string,genres:list/string); metadata optional. Validate finite, range, duplicate key, foreign key, timestamp và encoding; ghi reject counts. D01/D03 yêu cầu user-item pairs duy nhất. Nếu trùng, dừng và kiểm tra dữ liệu nguồn.
3. EDA: số ratings/users/items, sparsity/density, distribution rating/time/activity/movie popularity, genres, missing/duplicate, cohort cold, top support. User clustering từ train genre profiles (K-means, silhouette/interpretation) là phân tích exploratory tùy phạm vi đã duyệt.
4. Split primary đã được TV1 phê duyệt là global chronological cutoffs (80/10/10 percent events; timestamp ties cùng partition, nhóm tie ở cutoff nằm phía trước), warm returning users. Catalog gồm mọi item có rating train, kể cả zero-positive. Sensitivity 70/20 chỉ trong development horizon, ID riêng. Khóa cutoff và partition fingerprint trong processed manifest. Cold-item catalog/protocol riêng cần review availability.
5. Encode contiguous user/item indices fit train, store maps + raw IDs; val/test unknown flags; không silently drop. Feature transformations, graph, rule baskets, popularity fit train only. Primary không refit sau validation; val observations dùng filter tại test và không tham gia training feature. Xem [giao thức đánh giá](06_evaluation.md).
6. Save schema + splits bằng NPZ/JSON theo dataset/protocol version; manifest includes input SHA256, code revision/source hashes, config/lock fingerprints, counts, cutoffs và schema version. Dùng local immutable cache, không commit data.

## D03 implementation — shared preparation

Dùng lại prepared bundle đã tương thích. Khi cần chuẩn bị bundle mới, thiết lập môi trường và dữ liệu D01 theo [README](../README.md). Chạy lệnh cho protocol cần dùng.

```bash
uv run --locked --extra pipeline python -m movie_rec.data.prepare --protocol warm_topk_v1
uv run --locked --extra pipeline python -m movie_rec.data.prepare --protocol warm_topk_dev70_v1
```

`prepare.py` tái sử dụng loader D01/D02 và `global_temporal_split` đã audit, tính lại cutoff và đối chiếu D02 readiness trước ghi. `preparation.py` tạo train mapping/CSR, normalize train metadata, content profiles và các evaluation partitions. `prepared_io.py` ghi staging cùng filesystem, kiểm tra manifest + file SHA-256 rồi publish. Nếu bundle tồn tại, tái tạo trong staging, so fingerprint và kiểm chứng file hiện có. Identical bundle được dùng lại, incompatible/corrupt bundle trả lỗi và bảo toàn thư mục. Có thể chọn `--output-root` khác để kiểm tra tái lập độc lập.

Xem [báo cáo nghiệm thu D03](../reports/d03_pipeline.md).

### D02 evidence dependency (S03)

Ghi nhận tại S03, trước khi áp dụng S04 ở mục tiếp theo. Khi cần khảo sát bổ sung hoặc tái lập lịch sử, chọn lệnh tương ứng và ghi output local riêng.

```bash
uv run --locked --extra eda python -m movie_rec.data.eda_cli --output artifacts/d02_replay
uv run --locked --extra eda python -m movie_rec.data.eda_readiness --output artifacts/d02_replay/readiness.json
```

Readiness đối chiếu summary D02 trong `reports/`. Để tái lập provenance gốc, dùng commit `9fa148eafc82d9a55e4d2e54d8ed719888c4e433`. Xem [notebook EDA](../notebooks/ml1m_d02.ipynb) và [summary D02](../reports/d02_ml1m_summary.json).

`eda_cli.run_eda()` đã độc lập với `eda_readiness.run_review()` và `verify_math()`.
Quy trình EDA thông thường giữ nguyên xác minh D01, thống kê, biểu đồ và phân tích
feasibility/cohort. `run_review()` thực hiện audit mở rộng gồm đối chiếu raw rows,
kiểm chứng toán học độc lập, profile cohort và nghiên cứu cutoff sensitivity khi
cần tái lập evidence. S03 giữ nguyên các module vì quy trình đã được tách sẵn.
D03 hiện có hai phụ thuộc trực tiếp vào audit.

- `prepare._check_audit()` đọc `reports/d02_ml1m_summary.json` và
  `reports/d02_protocol_readiness.json`. Nó so SHA-256 summary với readiness,
  đối chiếu source inventory/archive hash D01, protocol snapshot (trừ `status`),
  cutoff và số event. Primary đối chiếu thêm positive pairs và số user/item
  zero-positive. Dev70 dùng dòng sensitivity 70% và development horizon.
  Cả hai đối chiếu train catalog, positive users, cold counts, eligible users,
  relevant pairs và candidate totals. Manifest ghi hash cả hai file evidence.
- `preparation.build_evaluation()` gọi `eda_readiness.cohort_audit()` cho mỗi
  partition, so số eligible users, relevant pairs và candidate totals với CSR,
  đồng thời lấy một số thống kê cohort. Hàm này dùng `eda_math_audit.distribution()`.
  D03 cũng lưu hash source của các module readiness/math audit trong manifest.

S04 xử lý các phụ thuộc trên như ghi nhận bên dưới. Dùng nguyên hai JSON evidence đã
duyệt để prepare. Chỉ định `--output` trong `artifacts/` khi chạy EDA replay hoặc
readiness vì cả hai CLI mặc định ghi vào `reports/`. Quy tắc threshold, cutoff,
cohort, train-only và lọc prior ratings tiếp tục áp dụng theo protocol đã phê duyệt.

Kiểm chứng S03 trên Python 3.12 gồm `test_eda.py`, `test_eda_readiness.py` và
`test_eda_smoke.py` (19 passed), hai CLI `--help`, Ruff và git diff --check đều đạt.
Smoke sử dụng archive toy và tạo đủ JSON, 10 figures. AI hỗ trợ phân tích phụ thuộc
và cập nhật hướng dẫn, TV1 review độc lập. Không chạy lại audit ML1M, full regression
hoặc đọc nhãn test thật.

### S04 — Data preparation simplification

D03 gọi `cohort_audit(..., include_profiles=False)` để giữ đối chiếu độc lập giữa
CSR và số eligible users, relevant pairs, candidate totals, đồng thời cung cấp đủ
thống kê cohort đã có trong manifest. Bỏ việc tính các profile cohort, chênh lệch
trung bình chuẩn hóa và phân tầng activity trong bước prepare. Audit lịch sử vẫn
dùng mặc định đầy đủ. `_check_audit()` tái sử dụng SHA-256 summary đã kiểm tra.

Hai JSON evidence D02 vẫn cần thiết để xác minh source, protocol snapshot, cutoff
và số liệu tham chiếu đã duyệt. Giữ mọi đối chiếu split/cohort, kiểm tra trực tiếp,
schema và fingerprint. Việc tính lại thống kê cohort cơ bản một lần mỗi partition
phục vụ cả kiểm chứng và `EvaluationPartition.statistics`. Hash mã nguồn thuộc
provenance, còn `processed_fingerprint` phụ thuộc identity và artifact hashes.
Prepared bundle hiện có vẫn dùng trực tiếp qua D04 loaders.

Kiểm chứng với Python 3.12 cho `test_preparation.py`, `test_shared_contract.py` và
`test_prepare_pipeline.py` đạt 29 tests. Fixture synthetic của cả primary và dev70
khớp S03 về artifact hashes, identity, các ma trận, thống kê cohort, candidate và
relevant IDs. D03 mới dùng lại được bundle synthetic do code S03 tạo. Hai train
bundle ML1M hiện có đọc thành công, fingerprint khớp report D03 lịch sử và một
checkpoint sidecar tương thích metadata. Ruff và git diff --check đạt. AI hỗ trợ
thay đổi và kiểm chứng local, TV1 review độc lập. Không tái tạo prepared ML1M,
chạy audit D02 đầy đủ, full regression hoặc mở nhãn test thật.

```text
data/processed/ml1m/<protocol_id>/
  manifest.json
  catalog/
    movies.json                  # catalog metadata đầy đủ local, ngoài model input
    users.npz                    # raw user ID catalog, không demographics
  train/
    mapping.npz                  # sorted user_ids, item_ids (int64)
    ratings.npz                  # explicit raw & internal columns
    explicit.npz                # float32 CSR
    observed.npz                # uint8 CSR, all train observations
    positive.npz                # uint8 CSR, ratings >=4
    movies.json                 # only train catalog, aligned item axis
    features.npz                # genre_labels, item_genres uint8, user_genre_profiles float32
    activity.npz                # user/item observed & positive counts int64
  evaluation/
    validation/
      ratings.npz               # raw/internal columns + unknown flags
      prior_observed.npz        # all train-rated pairs in mapped axes
      relevant.npz              # warm relevant positive pairs, binary CSR
      eligible_users.npz        # internal train user indices int64
    test/                       # same files, primary only; prior includes train+val
```

`manifest.json` chứa `schema_version=ml1m-prepared-v1`, `preprocessing_version=d03-v1`, `mapping_version=sorted-raw-id-v1`, source file checksums, protocol/config snapshot/hash, code base revision và source SHA-256, dependency lock, actual split counts/fractions/cutoff ties, logical split/mapping fingerprints, artifact hashes/sizes, validation, cohort/exclusion counts và `processed_fingerprint`. Hash semantic identity không phụ thuộc runtime; self-fingerprint của manifest kiểm tra nội dung. Kiểm chứng local không thay cho chữ ký publisher; D01 đã anchor raw files vào official archive. Mọi artifact data được Git ignore. NPZ dùng typed numerical arrays và CSR, load `allow_pickle=False`; UTF-8 JSON dùng cho metadata/manifest dễ kiểm tra. Không cần thêm Parquet engine hoặc dense user-item matrices.

### Model-facing interface (D04)

```python
from pathlib import Path
from movie_rec.data.prepared_io import load_train_bundle, load_evaluation_bundle

path = Path("data/processed/ml1m/warm_topk_v1")
train = load_train_bundle(path)
user_index = int(train.mapping.users.encode(1))
if user_index >= 0:
    # Negative pool is derived from TRAIN observed only.
    pool = train.negative_pool(user_index)
# TV2/evaluator only, separate reader; never pass this into a model's fit method.
validation = load_evaluation_bundle(path, "validation")
```

`TrainBundle` không có validation/test fields; loader verify và đọc chỉ `train/` kể cả khi test artifacts không tồn tại. `EvaluationPartition` đọc mapping và evaluation partition được chỉ định, kiểm tra relevant không overlap seen. Hai reader trả dataset/protocol ID và processed fingerprint để kiểm tra dùng đúng bundle. Raw IDs tại score boundary theo `Scorer`; internal nonnegative axis; unknown encode `-1`, decode invalid index trả lỗi. User/item mapping fit từ train, sort raw IDs tăng dần, không giả định raw IDs liên tục. Held-out unknown rows được giữ và flag tường minh.

| Phương pháp | Input chung |
|---|---|
| Most Popular | `train.activity["item_positive_count"]` theo mapped item axis |
| ItemCF | `train.positive` cho binary cosine theo item; `train.explicit` và `train.observed` dành cho optional explicit-rating variant |
| Content | `train.item_genres` (18 genre multi-hot taxonomy chính thức), `train.user_genre_profiles` = mean genre vector của positive train history |
| FP-Growth | `train.positive_basket(user_index)`, sorted unique mapped item indices, kể cả empty baskets |
| BPR-MF | `train.positive_pairs`, `train.negative_pool(user_index)` = catalog minus mọi train rating; held-out positives không được dùng để loại pool |
| EASE | `train.positive` sparse binary; solver/matrix inverse thuộc nhiệm vụ model |
| LightGCN | `train.graph_edges()` shape 2×E user-to-item edges; node user `0..U-1`, item `U..U+I-1`; TV3 tạo symmetric adjacency/normalization trên train |
| UserCF | `train.positive` cho binary cosine theo hàng user |

Zero-positive user giữ train mapping, empty basket, zero genre profile và isolated node; không eligible warm. Zero-positive item giữ candidate catalog và metadata, zero positive count/degree, vẫn có observed rating. Scoring/fallback và cold evaluation riêng phải thống nhất D04, log missing scores; chưa có trained embeddings. Rating vắng mặt là missing explicit feedback; CSR structural zero chỉ dùng cho lưu trữ, `observed` mask phân biệt observed/absent. Đọc docs/04_methods.md và references R1–R5, R8–R11 cho nền tảng Data Mining; slide gốc chưa được cung cấp.
## Handoff
TV1 bàn giao `TrainBundle` và `EvaluationBundle` qua các reader độc lập, fixture, schema, manifest và CLI. D04 bổ sung raw-ID accessors, `BundleMetadata`, `NegativeSampler`, capability và fallback wrapper. `EvaluationPartition` và `load_evaluation_partition` vẫn sử dụng được. Xem [D04 shared contract](15_shared_data_contract.md) cho schema từng field, ví dụ cho từng thành viên và [evidence D05](16_data_handover.md) cho checklist bàn giao lịch sử.
