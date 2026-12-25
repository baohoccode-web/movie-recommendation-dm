# D05 — Data Foundation handover

TV1 đã phê duyệt kỹ thuật D04; Data Foundation đã merge trong PR #1. Tài liệu này giữ evidence và cách tái lập bàn giao dữ liệu. Xem [R01](r01_final_release.md) cho bàn giao release hiện hành. Contract `shared-data-v1`, schema và protocol theo [D04 specification](15_shared_data_contract.md). Báo cáo kiểm chứng tại [D05 readiness](../reports/d05_handover_readiness.md).

## Chuẩn bị trên máy thành viên

Làm việc trên branch của task hiện tại, với Python 3.12 và uv. Đọc [điều khoản dataset](03_datasets.md) và chạy từ repo root. Dùng lại prepared bundle local tương thích theo [D04 §1](15_shared_data_contract.md#1-chuẩn-bị-local-trên-máy-thành-viên); chỉ thực hiện setup, acquisition và preparation khi cần. Tên branch PR lịch sử là `feat/d05-data-handover`; bộ lệnh đầy đủ tại D04 §1 dành cho tái lập nghiệm thu D05. Không cần fetch nhánh cũ để dùng bundle hiện hành. Trên OneDrive nếu uv gặp lỗi hardlink, dùng `uv sync --link-mode copy --locked --group dev --extra eda --extra pipeline`. Data và model artifacts lưu local.

Nếu Windows gặp lỗi chứng chỉ khi tải archive, xem CA bundle ở [D01](03_datasets.md). Nếu pytest báo Access Denied trên thư mục Temp mặc định, dùng `uv run --locked --extra eda --extra pipeline pytest --basetemp artifacts/d05-test-tmp`. Dùng thư mục test riêng, pytest sẽ dọn basetemp khi chạy lại.

## TV1: data, Most Popular, ItemCF, Content

Chạy các đoạn Python theo thứ tự trong cùng session (`uv run --locked --extra eda --extra pipeline python`). Các ví dụ chỉ kiểm tra input và boundary.

```python
from pathlib import Path

from movie_rec.data.prepared_io import load_train_bundle

path = Path("data/processed/ml1m/warm_topk_v1")
train = load_train_bundle(path)
pop_counts = train.popularity
explicit, observed, positives = train.explicit, train.observed, train.positive
genres, profiles = train.item_genres, train.user_genre_profiles
assert pop_counts.shape == (train.mapping.shape[1],)
assert explicit.shape == observed.shape == positives.shape
assert genres.shape[1] == profiles.shape[1] == 18
print(train.mapping.shape, train.metadata.processed_fingerprint)
```

Most Popular dùng positive counts; ItemCF chọn binary hoặc explicit theo variant đã review, dùng observed mask cho explicit; Content dùng genres và positive train profiles.

## TV2: FP-Growth, EASE, evaluator

```python
from movie_rec.data.prepared_io import load_evaluation_bundle

baskets = [train.positive_basket(u) for u in range(train.mapping.shape[0])]
ease_input = train.positive
validation = load_evaluation_bundle(path, "validation")
user = validation.eligible_user_ids[0]
candidates = validation.candidate_ids(user)
relevant = validation.relevant_ids(user)
prior = validation.prior_observed_ids(user)
assert set(candidates) == set(train.catalog_ids) - set(prior)
assert set(relevant) <= set(candidates)
print(len(baskets), ease_input.shape, len(validation.eligible_user_ids))
```

FP-Growth dùng internal item baskets; EASE dùng binary CSR. Model API `score(raw_user, raw_candidates)` trả mapping finite scores, omit unsupported items. Ví dụ kiểm tra ranking/fallback bằng dummy scorer chỉ trên một validation user:

```python
from movie_rec.evaluation.recommendation import recommend_with_fallback, summarize_fallback


class DummyScorer:
    def score(self, user_id, candidate_ids):
        return {}


result = recommend_with_fallback(train, validation, DummyScorer(), user, 5)
assert set(result.item_ids) <= set(candidates)
assert result.fallback_count == len(result.item_ids)
audit = summarize_fallback([result], validation)
assert audit["users_with_fallback"] == 1
```

Shared rank supported-first, ties raw ID tăng; fallback chỉ trên unscored eligible candidates theo positive train counts giảm/raw ID tăng. Invalid score báo lỗi. Xem [evaluation](06_evaluation.md) cho Precision/Recall/NDCG@5/10/20, NDCG@10 primary, macro averaging, coverage, novelty và cohort reporting. Audit fallback ghi unsupported entries, users/rate, counts và pre/post coverage theo K. Metrics runner thuộc E01.

## TV3: BPR-MF, LightGCN

```python
from movie_rec.data.negative_sampling import NegativeSampler

pairs = train.positive_pairs
u, i = map(int, pairs[0])
raw_user = int(train.mapping.users.decode(u))
raw_item = int(train.mapping.items.decode(i))
assert int(train.mapping.users.encode(raw_user)) == u
assert int(train.mapping.items.encode(raw_item)) == i
negatives = NegativeSampler(train, seed=42).sample_for_pair(u, i, count=4)
assert set(negatives) <= set(train.negative_pool(u))
edges = train.graph_edges()
assert edges.shape == (2, len(pairs))
assert edges[1, 0] == train.mapping.shape[0] + i
print(pairs.shape, edges.shape, negatives.dtype)
```

Sampler chỉ dùng train positives và unseen train catalog; empty pool trả empty array. Low ratings vẫn là observed. Zero-positive entities giữ mapping, catalog và isolated graph nodes; zero-positive user không eligible warm. Adapter không có tín hiệu hợp lệ phải omit score; capability opt-in dành cho tín hiệu legit như content features. TV3 tạo symmetric adjacency/normalization từ train graph.

## Checklist nghiệm thu

Các automated checks được ghi tại báo cáo D05. Hộp bên dưới ghi trạng thái **human acceptance pending** tại thời điểm bàn giao D05. Đây là checklist nghiệm thu data foundation. Với task model tiếp theo, thực hiện kiểm tra tính đúng đắn và tích hợp D04/E01 theo [quality gates](13_quality.md), sử dụng các ví dụ ở trên khi phù hợp.

- [ ] TV1 xác minh fresh clone từ SHA trong PR, lock, archive SHA-256, raw validation, hai processed manifests, contract output và tests.
- [ ] TV1 chạy ví dụ Most Popular, ItemCF, Content; xác nhận train-only data/feature axes.
- [ ] TV2 chạy ví dụ FP-Growth/EASE và evaluator; đối chiếu eligible, relevant, all-prior candidates, ranking ties và fallback/metrics denominators.
- [ ] TV2 xác nhận [D04 checklist](15_shared_data_contract.md#8-review-trước-d05), quy định test chỉ sau lock.
- [ ] TV3 chạy ví dụ graph/sampler, kiểm tra raw/internal roundtrip, empty/zero-positive entities và artifact compatibility.
- [ ] TV3 xác nhận [D04 checklist](15_shared_data_contract.md#8-review-trước-d05) và capability rule.
- [ ] PM kiểm tra PR diff, Linux CI trên PR head, independent review và chấp thuận của các thành viên trước merge.

Ghi SHA, nền tảng, output và reviewer thực tế vào PR khi review hoàn tất. D05 không triển khai model algorithms hoặc test metrics.
