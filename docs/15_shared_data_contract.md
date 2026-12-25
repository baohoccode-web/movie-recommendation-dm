# D04 — Shared Data Contract

D03 đã được TV1 nghiệm thu tại commit `c851da4c48962ad41e9589e60fdd818bae24992a`. D04 bổ sung interface `shared-data-v1` trên schema và protocol D03. Mọi model dùng chung dữ liệu chuẩn bị sẵn. Contract đã được tích hợp trong release MovieLens 1M; phần kiểm tra lịch sử bên dưới giữ nguyên để tái lập. Xem [R01](r01_final_release.md) cho trạng thái và bàn giao hiện hành. Thiết kế nghiên cứu và các cutoff đã được duyệt tại [D03 pipeline](05_data_pipeline.md) và [evaluation](06_evaluation.md).

## 1. Chuẩn bị local trên máy thành viên

Python 3.12, Git và uv. Sau khi đọc điều khoản MovieLens tại [dataset governance](03_datasets.md), làm việc từ repo root trên branch của task hiện tại.

Khi phát triển adapter, dùng lại prepared bundle local của protocol cần thiết qua `load_train_bundle` ở §2. Loader kiểm tra manifest và các file train; evaluator đọc partition được phép bằng loader riêng. Nếu bundle đã có và tương thích, không cần chạy lại acquisition, preparation, compatibility CLI hay bộ kiểm thử nghiệm thu D04 cho từng adapter. Nếu thiếu bundle, dùng acquisition khi cần và chạy preparation cho protocol cần thiết; nếu loader báo lỗi tương thích hoặc integrity, xử lý nguyên nhân và bảo toàn artifacts theo [D03 pipeline](05_data_pipeline.md).

Bộ lệnh đầy đủ dưới đây phục vụ thiết lập mới và tái lập nghiệm thu D04; áp dụng các kiểm tra phù hợp với task theo [quality gates](13_quality.md).

```bash
uv sync --locked --group dev --extra eda --extra pipeline
uv run --locked --extra eda --extra pipeline python -m movie_rec.data
uv run --locked --extra eda --extra pipeline python -m movie_rec.data.prepare --protocol warm_topk_v1
uv run --locked --extra eda --extra pipeline python -m movie_rec.data.prepare --protocol warm_topk_dev70_v1
uv run --locked --extra eda --extra pipeline python -m movie_rec.data.contract_check data/processed/ml1m/warm_topk_v1 data/processed/ml1m/warm_topk_dev70_v1
uv run --locked --extra eda --extra pipeline pytest
uv run --locked --extra eda --extra pipeline ruff check .
uv lock --check
```

Hai extras `eda`, `pipeline` cung cấp pandas/NumPy/SciPy và công cụ EDA đã khóa trong `uv.lock`. Dataset được lưu và xác minh local. Xem layout NPZ/JSON, SHA-256, source provenance và lưu ý tạo lại bundle tại [data pipeline](05_data_pipeline.md). `schema_version=ml1m-prepared-v1`, `preprocessing_version=d03-v1`, `mapping_version=sorted-raw-id-v1`. Các manifest D03 lưu source hash lúc sinh dữ liệu. D04 đọc và kiểm chứng bundle cũ, dùng fingerprint nội dung để kết nối train/evaluation. Nếu cần kiểm chứng generation hash gốc, checkout D03 tại SHA trên. CLI D04 đọc train và validation của từng bundle, không chạy thuật toán model.

## 2. TrainBundle

```python
from pathlib import Path
from movie_rec.data.prepared_io import load_train_bundle

path = Path("data/processed/ml1m/warm_topk_v1")
train = load_train_bundle(path)
```

Gọi loader với thư mục protocol. Loader kiểm tra manifest và đúng các file `train/`. `TrainBundle` chứa metadata định danh, các mảng và train metadata. `processed_fingerprint` là hash opaque định danh toàn bộ prepared bundle, không cho biết held-out labels. Dữ liệu trong bundle không có path, loader hoặc evaluation partition. Model fitting chỉ nhận `train`; code của model phải tuân thủ giới hạn này. Python không sandbox filesystem. Mỗi model lấy bundle riêng hoặc copy các mảng trước khi thay đổi chúng.

Ký hiệu U = train users, I = items có rating train, N = train rating rows, P = số positive pairs train, G = 18 genres. Internal indices bắt đầu từ 0 và theo raw ID đã sort tăng dần.

| Field / method | Shape | Dtype / biểu diễn | Ý nghĩa |
|---|---|---|---|
| `mapping.users.raw_ids`, `mapping.items.raw_ids` | U, I | `int64`, sorted unique | train axes, gồm zero-positive |
| `ratings.user_id`, `item_id`, `timestamp` | N | `int64` | raw IDs, UTC Unix seconds |
| `ratings.user_index`, `item_index` | N | `int64` | mapped pairs |
| `ratings.rating` | N | `float32` | explicit 1–5 |
| `ratings.unknown_user`, `unknown_item` | N | bool | train luôn false |
| `explicit` | U×I | SciPy CSR `float32` | giá trị rating, absent là structural zero |
| `observed`, `positive` | U×I | SciPy CSR `uint8` | binary, all ratings / rating >= threshold |
| `positive_pairs` | P×2 | `int64` | `(user_index, item_index)` |
| `activity` | U hoặc I | `int64` | `user_observed_count`, `user_positive_count`, `item_observed_count`, `item_positive_count` |
| `popularity` | I | `int64` copy | positive count theo item index |
| `catalog_ids` | I | tuple raw `int` | shared train candidate catalog |
| `movies` | I | list dict | `item_id` raw int, `title` str, `genres` list[str], aligned |
| `item_genres` | I×G | `uint8` | multi-hot, cột theo `GENRE_LABELS` |
| `user_genre_profiles` | U×G | `float32` | mean genre vector của positive train items; zero nếu không có positive |
| `positive_basket(u)` | positive count của u | integer ndarray | sorted item indices, unique |
| `negative_pool(u)` | I − observed count của u | integer ndarray | unseen train indices |
| `graph_edges()` | 2×P | `int64` | user node u, item node U+i; một edge/positive |
| `threshold` | scalar | int | 4 theo protocol hiện hành |
| `dataset_id`, `protocol_id`, `processed_fingerprint`, `metadata` | scalar/dataclass | str, `BundleMetadata` | phiên bản và fingerprints |

CSR dùng canonical sorted indices; index dtype của SciPy tùy kích thước, consumer có thể cast sang `int64` cho tensor. `BundleMetadata` gồm dataset/protocol/processed fingerprint, schema/preprocessing/mapping version, source fingerprint, train split fingerprint, user/item mapping fingerprints (toàn bộ string). `require_compatible_bundles` so toàn bộ metadata trước scoring.

## 3. EvaluationBundle và raw-ID boundary

```python
from movie_rec.data.prepared_io import load_evaluation_bundle

validation = load_evaluation_bundle(path, "validation")
for raw_user in validation.eligible_user_ids[:1]:
    candidates = validation.candidate_ids(raw_user)
    relevant = validation.relevant_ids(raw_user)
    seen = validation.prior_observed_ids(raw_user)
```

`EvaluationBundle` alias của `EvaluationPartition`; `load_evaluation_bundle` alias của loader D03. Partition phải chỉ định tường minh. Dùng validation khi phát triển; test chỉ mở bởi evaluator đã được ủy quyền sau khi protocol/model được khóa. Sensitivity chỉ có validation.

| Field / method | Shape | Dtype / biểu diễn |
|---|---|---|
| `name` | scalar | str `validation` hoặc `test` |
| `mapping`, `metadata`, dataset/protocol/fingerprint | như train | cùng version và axes |
| `ratings` | N_partition | như train, `unknown_user/item` có thể true, index sentinel -1 |
| `prior_observed`, `relevant` | U×I | binary canonical CSR `uint8` |
| `eligible_users` | E | internal user `int64` |
| `eligible_user_ids` | E | tuple raw int |
| `candidate_catalog_ids` | I | tuple raw int |
| `candidate_ids(raw_user)`, `relevant_ids(raw_user)`, `prior_observed_ids(raw_user)` | theo user | tuple raw int, sorted |
| `is_eligible(raw_user)` | scalar | bool |
| `statistics` | aggregate dict | cohort sizes, reasons, counts, top-K feasibility |

Validation prior = all train observations. Test prior = all train + validation observations trên train axes. Candidates = train catalog trừ prior, gồm cả zero-positive items. Relevant = held-out rating >=4 thuộc candidate set của user có positive train history. Primary eligible user phải có ít nhất một relevant. Không có quyền tự bỏ candidate khó hoặc tự tạo tập test. `candidate_indices`/`relevant_indices` và `eligible_users` của D03 vẫn là internal.

Mapping `encode` nhận raw integer scalar hoặc array, unknown trả `-1`; `decode` nhận internal indices và từ chối âm hoặc vượt range. Không dùng sentinel để index tensor. Float, string, boolean ID bị từ chối. `is_eligible` trả false cho raw ID không có trong train. Các accessor theo user báo `UnknownEntityError` cho unknown ID. User biết trong train nhưng không eligible có thể kiểm tra history; shared primary ranking wrapper sẽ từ chối scoring. Cold-start user/item phải có protocol riêng.

## 4. Model API, artifact và zero-positive

`movie_rec.contracts.Recommender` mở rộng `Scorer` hiện có. Chữ ký `fit(train: TrainBundle) -> None`, `score(user_id: int, candidate_ids: Sequence[int]) -> Mapping[int, float]`, `save(directory: Path) -> None`, `load(directory: Path, train: TrainBundle) -> Self`, property `capabilities: ModelCapabilities`. Batching có thể bổ sung sau. Model score chỉ nhận raw IDs; trả subset mapping raw item ID -> finite numeric score. Omit key thể hiện unsupported, kể cả empty mapping. Unknown/out-of-candidate score, NaN, infinity và lỗi kỹ thuật được evaluator báo lỗi.

Mỗi adapter tương lai cần lưu `ModelArtifactMetadata.from_train(model_id, model_version, train).save(directory / "model_metadata.json")`. Tạo thư mục artifact mới trước khi save. Trong `load`, gọi `ModelArtifactMetadata.load_for_train(path, train, model_id=..., model_version=...)` rồi mới đọc model state. Sidecar kiểm tra contract version, model identity/version, toàn bộ bundle metadata. File đã có không bị overwrite. Model state format, checksum weights, commit/config/device/seed thuộc model/run artifact sau D04 (xem [architecture](07_architecture.md)).

Zero-positive entities giữ nguyên train mapping/catalog. Primary warm cohort loại zero-positive users. Latent/graph model phải omit score cho item chỉ có embedding ngẫu nhiên chưa học. Capability mặc định `ModelCapabilities(False)`; adapter chỉ opt-in `True` khi có tín hiệu phù hợp cho zero-positive items, ví dụ Content dùng metadata hoặc Popularity dùng count 0 hợp lệ. Khai báo capability không tự chứng minh nguồn điểm, reviewer kiểm chứng adapter trong task model. Các phương pháp khác omit unsupported keys nếu thiếu tín hiệu; zero-positive items vẫn nằm trong shared candidate pool.

## 5. TV1 — Most Popular, ItemCF, Content

```python
counts = train.popularity
binary = train.positive
explicit, observed_mask = train.explicit, train.observed
genres, profiles = train.item_genres, train.user_genre_profiles
raw_item = train.catalog_ids[0]
assert int(train.mapping.items.encode(raw_item)) == 0
```

Most Popular dùng positive counts, ItemCF dùng binary hoặc explicit variant đã được phê duyệt cùng observed mask. Content dùng genre metadata và train-only profile. Không fit similarity/profile trên validation. Model algorithms thuộc nhiệm vụ sau D04.

## 6. TV2 — FP-Growth, EASE, evaluator và fallback

```python
from movie_rec.evaluation.recommendation import recommend_with_fallback, summarize_fallback

baskets = [train.positive_basket(u) for u in range(train.mapping.shape[0])]
ease_input = train.positive


# Khi có scorer được review, evaluator gọi chung cho từng K:
def audit_recommendations(scorer, k):
    results = [
        recommend_with_fallback(train, validation, scorer, u, k)
        for u in validation.eligible_user_ids
    ]
    return summarize_fallback(results, validation)
```

FP-Growth dùng basket nội bộ; EASE dùng binary CSR. Sau khi adapter trả score trên toàn bộ raw candidate tuple, wrapper kiểm tra từng entry và capability. Rank supported items theo score giảm, raw ID tăng khi tie. Nếu còn thiếu K, rank candidate chưa có score bằng positive train count giảm và raw movie ID tăng, nối cuối danh sách. Zero counts vẫn tham gia fallback. Hai thứ tự riêng giữ score scale của model. Không rerank dựa trên label validation, không duplicate hoặc reintroduce seen; nếu candidate count < K trả danh sách ngắn hơn. `RecommendationResult` ghi `user_id`, partition/fingerprint, K, candidate/supported counts, model/fallback tuples; `item_ids` nối hai tuple.

`summarize_fallback` nhận các result cùng K, bundle và partition, mỗi user một lần. Report số users thực sự xử lý, eligible users, users dùng fallback, số fallback recommendations, số unsupported candidate entries (tổng candidate count trừ supported count), candidate score coverage = supported/candidates, user-level fallback rate = users có fallback/users xử lý, catalog coverage trước fallback = distinct model-recommended raw IDs/I, coverage sau fallback = distinct union/I. Rate có mẫu số 0 trả `None`. Đây là diagnostic, chưa tính relevance metrics. TV2 phải review công thức và wiring vào evaluator tại E01.

## 7. TV3 — BPR-MF và LightGCN

```python
from movie_rec.data.negative_sampling import NegativeSampler

sampler = NegativeSampler(train, seed=42)
pairs = train.positive_pairs
if len(pairs):
    u, i = map(int, pairs[0])
    negatives = sampler.sample_for_pair(u, i, count=4)
edges = train.graph_edges()
user_count, item_count = train.mapping.shape
```

Positive pair phải tồn tại trong train positive CSR. Negative pool gồm mọi item train catalog user chưa từng rating trong train, kể cả held-out positive tương lai nếu chưa observed. Rating thấp là observed và bị loại khỏi pool. Dùng RNG NumPy riêng có seed, cùng seed và thứ tự call cho cùng kết quả. `count` là số mẫu, mặc định có replacement, cho phép `replace=False` nếu đủ pool. Empty pool hoặc count=0 trả empty `int64`; skip/report cặp train. Zero-positive user không có training pair; invalid pair/index/count báo lỗi. Không có dense U×I negative matrix. Với sorted seen indices, lấy uniform rank k trong unseen pool rồi cộng số seen indices trước phần tử thứ k. Binary search trên `seen - arange(len(seen))` xác định offset; chi phí theo observed row và số samples. TV3 tạo symmetric adjacency/normalization từ graph edges train-only, giữ isolated nodes. Đọc BPR/LightGCN references trong [methods](04_methods.md) và [references](11_references.md); D04 chỉ xác minh input.

## 8. Review trước D05

Phần dưới ghi trạng thái lịch sử khi D04 được đề xuất, không phải danh sách việc còn mở ở release hiện tại.

**TV2 — chưa review**

- [ ] Đối chiếu protocol, cohort, relevant, candidates và all-prior filtering trên synthetic fixture.
- [ ] Xác minh raw IDs, deterministic ranking, missing/invalid score handling và zero-positive policy.
- [ ] Xác nhận supported-first fallback, coverage, rate và mẫu số; thống nhất integration E01.
- [ ] Chạy lại smoke checks, tests và so schema/fingerprint với D03.

**TV3 — chưa review**

- [ ] Kiểm tra graph node offsets, isolated users/items và sparse dtypes.
- [ ] Kiểm tra train-only uniform negatives, reproducible seed/call order, empty pools và zero-positive pairs.
- [ ] Xác nhận adapter capability không dùng untrained random embeddings, score raw IDs.
- [ ] Kiểm tra model metadata compatibility và load error; chạy fixture/test trên máy TV3.

TV1/PM review tổng hợp trước D05 Data Handover và contract lock. Chưa có benchmark hoặc model training. Kết quả kiểm chứng tại [D04 readiness](../reports/d04_integration_readiness.md).
