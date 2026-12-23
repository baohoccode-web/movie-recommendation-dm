# M01 — Most Popular (POP)

**Sử dụng hiện hành.** Xem [E01](e01.md) cho runner validation và [Roadmap](../08_roles_and_roadmap.md#current-implementation-status) cho trạng thái adapter. Dùng lại prepared bundle tương thích theo [D04](../15_shared_data_contract.md). Phần smoke và final review bên dưới ghi evidence tại thời điểm M01, gồm các ghi nhận pending lúc đó.

## Cơ sở và vai trò baseline

Most Popular xếp hạng phim theo tần suất được yêu thích trong lịch sử train chung.
Anelli et al. (2022), bảng 2, sử dụng MostPop làm baseline không cá nhân hóa với
số lượt tương tác train. Trong giao thức dự án, tương tác được tính vào popularity
khi rating >= 4 theo D04. Đây là một đối chứng đơn giản để đánh giá giá trị tăng
thêm của các model cá nhân hóa dưới cùng candidates, cohort và metrics.

## Công thức

Gọi $U$ là tập train users, $I$ là catalog phim có ít nhất một rating train,
$X$ là ma trận binary positive train và $C_u$ là tập raw candidate IDs của user $u$.

$$X_{ui} = \mathbf{1}\{(u,i)\text{ có rating train }\ge 4\}$$

$$p_i = \sum_{v\in U} X_{vi}, \qquad s(u,i) = p_i \quad (i\in C_u\cap I)$$

`train.popularity` cung cấp sẵn $p_i$ kiểu `int64`, cùng thứ tự với
`train.catalog_ids`. `fit` ánh xạ mỗi raw ID sang count và giữ cả count bằng 0.
Ví dụ, hai rating train 4 và 5 cho phim 100 cho score 2, một rating 3 cho phim
200 cho score 0. Rating validation dù bằng 5 cũng không làm thay đổi count.
Score độc lập với user ID, vì vậy các user có thể nhận thứ tự khác nhau do tập
candidates khác nhau. Score biểu diễn số lượt positive trên train, dùng để xếp hạng.

## Implementation và pseudocode

`movie_rec.models.pop.MostPopular` tuân thủ `Recommender` trong `contracts.py`.
Config dùng `configs/models/pop.json` với `id=pop`, `params={}`. Model deterministic,
không có hyperparameter cần tuning, ngân sách một cấu hình.

```text
FIT(train):
    metadata = ModelArtifactMetadata.from_train(pop, version, train)
    counts = train.popularity
    validate counts shape, int64 and range [0, number of train users]
    state = map(train.catalog_ids, counts)

SCORE(raw_user_id, raw_candidate_ids):
    require fitted model and integer raw IDs
    return {i: float(state[i]) for i in raw_candidate_ids if i in state}

RECOMMEND(train, validation, user, K):  # shared D04 wrapper
    candidates = validation.candidate_ids(user)
    scores = SCORE(user, candidates)
    rank supported items by (-score, raw item ID)
    append train-popularity fallback only for remaining unsupported candidates
    return first K items (or all if fewer than K)
```

`score` omit raw item ID không có trong train, reject float/string/bool IDs, giữ
score 0 cho phim train không có positive. Vì score toàn cục, raw user ID nguyên
chưa có trong train vẫn có thể gọi trực tiếp `score`; wrapper D04 kiểm tra user
thuộc warm eligible cohort trước khi scoring. Candidate filtering, tie-breaking
và fallback được thực hiện bởi `recommend_with_fallback` và `rank_candidates`.
Capability `supports_zero_positive_items=True` phù hợp với count 0 có nghĩa.

Artifact gồm `pop_counts.json` chứa ánh xạ raw item ID -> integer count và
`model_metadata.json` từ `ModelArtifactMetadata`. Model version `1`. Load kiểm
tra contract version, model identity/version, schema và toàn bộ fingerprints
trước khi đọc state. State phải có đúng raw IDs và integer counts khớp
`train.popularity` của bundle được xác minh. File đã tồn tại bị từ chối khi save.
Dùng thư mục artifact mới cho mỗi run. Metadata được ghi sau state, nên artifact
thiếu metadata do save gián đoạn sẽ bị từ chối khi load.

## Độ phức tạp

Gọi $P$ là số positive pairs train, $I$ là số phim train, $C$ là số candidates.
D04 chuẩn bị popularity từ positive matrix với thời gian $O(P+I)$. Với
`train.popularity` đã có sẵn, adapter fit $O(I)$ thời gian và bộ nhớ state
$O(I)$. Score $O(C)$ kỳ vọng bằng dictionary lookup, bộ nhớ output $O(C)$.
Shared ranking sort $O(C\log C)$ thời gian và $O(C)$ bộ nhớ. Save/load $O(I)$,
bao gồm đối chiếu state với train. Adapter không thực hiện matrix multiplication.

## Ưu điểm, hạn chế và popularity bias

- Tính toán nhẹ, dễ giải thích và tái lập. Count 0 vẫn là score hợp lệ, do đó
  toàn bộ shared train catalog có thể được score.
- Ưu tiên phim được nhiều user đánh giá tích cực; không học sở thích cá nhân,
  mức rating cụ thể, thời gian, genre hay thay đổi xu hướng sau train cutoff.
- Tần suất phản ánh cả exposure, mức độ hoạt động và sở thích trong dữ liệu.
  Phim long-tail dễ ít xuất hiện trong top-K, có thể giảm catalog coverage và
  novelty. Abdollahpouri et al. (2019) nghiên cứu vấn đề này.
- Item chưa từng được quan sát trong train catalog nằm ngoài primary protocol.
  Cold-start evaluation là nhiệm vụ theo protocol riêng.

## Smoke test và tái lập

Run M01, TV1, 19/12/2026. Base commit
`9840da513a9e128813c5bffb8c39234183a4afed` trên branch `feat/m01-most-popular`,
working tree chứa implementation M01 chưa commit. CPU Windows 11, Intel64 Family
6 Model 186 Stepping 2, Python 3.12.16, NumPy 2.5.5, môi trường `.venv` hiện có.

- Dataset `ml1m`, primary `warm_topk_v1`, global temporal 80/10/10, rating >=4.
- Processed fingerprint `515f4540dd4f562784b410c8423befa2b8d0a2565d3a4790b35db1795a30cf9c`.
- Train split fingerprint `9c660c3df74e284309999cbcfe3627bf32d7b472a9b612f28bd433a4cc190c3f`.
- `load_train_bundle` và D04 `check_model_inputs` thành công trên 800.168 ratings,
  5.400 users, 3.662 items, 463.021 positive pairs, 193 zero-positive items.
- 492 validation warm eligible users, chọn 5 user ở các vị trí trải đều trong
  `eligible_user_ids`. K=5, 10, 20, tổng 15 lượt wrapper. Không có seed ngẫu nhiên.

Từ repository root, chạy trong `uv run --locked --extra pipeline python`
(Windows có thể dùng `.venv/Scripts/python.exe` sau khi sync):

```python
import json
import tempfile
from collections import Counter
from pathlib import Path
from shutil import copy2, copytree
from statistics import median
from time import perf_counter

from movie_rec.data.prepared_io import load_train_bundle, load_evaluation_bundle
from movie_rec.data.contract_check import check_model_inputs
from movie_rec.evaluation.recommendation import recommend_with_fallback
from movie_rec.models.pop import MostPopular

path = Path("data/processed/ml1m/warm_topk_v1")
config = json.loads(Path("configs/models/pop.json").read_text(encoding="utf-8"))
assert config["id"] == MostPopular.model_id and config["params"] == {}
root = Path(tempfile.mkdtemp(prefix="m01-final-", dir="artifacts"))
isolated = root / "train-only"
isolated.mkdir()
copy2(path / "manifest.json", isolated / "manifest.json")
copytree(path / "train", isolated / "train")
assert {entry.name for entry in isolated.iterdir()} == {"manifest.json", "train"}
train = load_train_bundle(isolated)
assert train.threshold == 4
check_model_inputs(train)
ratings = train.ratings
assert len(set(zip(ratings.user_id.tolist(), ratings.item_id.tolist(), strict=True))) == len(ratings)
assert set(ratings.item_id.tolist()) == set(train.catalog_ids)
start = perf_counter()
row_counts = Counter(
    int(item) for item, rating in zip(ratings.item_id, ratings.rating, strict=True) if rating >= 4
)
counts = {item: row_counts[item] for item in train.catalog_ids}
count_audit_ms = (perf_counter() - start) * 1000
assert list(counts.values()) == train.popularity.tolist()
model = MostPopular(**config["params"])
start = perf_counter()
model.fit(train)
fit_ms = (perf_counter() - start) * 1000
assert model.score(99999999, train.catalog_ids) == counts
artifact = root / "checkpoint"
model.save(artifact)
restored = MostPopular.load(artifact, train)
assert restored.score(99999999, train.catalog_ids) == counts
assert not (isolated / "evaluation").exists()
validation = load_evaluation_bundle(path, "validation")
users = validation.eligible_user_ids
sample = [users[index * (len(users) - 1) // 4] for index in range(5)]
assert len(set(sample)) == 5
score_ms, wrapper_ms = [], []
candidate_sizes = []
for user in sample:
    candidates = validation.candidate_ids(user)
    candidate_sizes.append(len(candidates))
    start = perf_counter()
    scores = model.score(user, candidates)
    score_ms.append((perf_counter() - start) * 1000)
    assert scores == {item: float(counts[item]) for item in candidates}
    assert restored.score(user, candidates) == scores
    for k in (5, 10, 20):
        start = perf_counter()
        result = recommend_with_fallback(train, validation, model, user, k)
        wrapper_ms.append((perf_counter() - start) * 1000)
        assert len(result.item_ids) == min(k, len(candidates))
        assert set(result.item_ids) <= set(candidates)
        assert not set(result.item_ids) & set(validation.prior_observed_ids(user))
        assert result.unsupported_candidate_count == result.fallback_count == 0
        assert result.item_ids == tuple(sorted(candidates, key=lambda i: (-counts[i], i))[:k])
        assert result == recommend_with_fallback(train, validation, restored, user, k)

print(count_audit_ms, fit_ms, median(score_ms), median(wrapper_ms), sum(wrapper_ms))
print(min(candidate_sizes), max(candidate_sizes))
print(sum(file.stat().st_size for file in artifact.iterdir()))
```

| Đo lường local | Kết quả |
|---|---:|
| Fit (không gồm load/verify train) | 0,794 ms |
| Score median, 5 users | 5,115 ms/user |
| Wrapper median, 15 lượt | 20,910 ms/lượt |
| Wrapper total, 15 lượt | 345,267 ms |
| Số candidate/user trong mẫu | 2.965–3.631 |
| Unsupported / fallback recommendations | 0 / 0 |
| State JSON | 35.792 bytes |
| Metadata JSON | 796 bytes |
| Tổng artifact | 36.588 bytes |

Mọi lượt kiểm tra đúng candidate eligibility, loại prior seen, thứ tự score/raw
ID và equivalence sau load. Timing là một lần đo smoke trên CPU, không bao gồm
load bundle, save/load model và assertions. Chưa đo peak RAM/VRAM hoặc benchmark
toàn cohort. Artifact nằm trong `artifacts/m01-pop-xvh9flhx/`, được Git ignore.

**Evaluation pending** vì main và danh sách branch remote tại pre-flight chưa có
E01. Khi E01 sẵn sàng, dùng evaluator chung cho toàn bộ validation cohort theo
K=5,10,20 với NDCG@10 primary. Run M01 chỉ mở train và validation của MovieLens 1M.

## Final review M01

Hai lượt review AI độc lập theo standards và spec (base `9840da5`) xác nhận adapter
tuân thủ `shared-data-v1`. Không cần thay đổi thuật toán. Kiểm chứng bổ sung dùng
rating rows từ training partition: xác nhận mỗi user-item pair duy nhất, đếm trực
tiếp theo raw item ID khi rating >=4 và điền 0 cho các item còn lại trong catalog.
Kết quả khớp với score model và `train.popularity` trên cả 3.662 item, 800.168
ratings, 463.021 positive pairs, 193 zero-positive items. Bản sao chỉ có manifest
và thư mục train đã load/verify, fit, score, save, load thành công trước khi mở
validation. Test labels thật chưa được mở; script chỉ dùng validation cho smoke.

| Chỉ số tái lập final review | Kết quả |
|---|---:|
| Đếm độc lập từ rating rows (Python Counter) | 419,709 ms |
| Fit từ popularity đã chuẩn bị | 0,704 ms |
| Score median, 5 users | 4,133 ms/user |
| Shared wrapper median, 15 lượt | 19,181 ms/lượt |
| Shared wrapper total | 424,275 ms |
| So sánh chính xác Top-K với count độc lập | 15/15 |
| Unsupported / fallback | 0 / 0 |
| Artifact JSON và metadata | 36.588 bytes |

Các số đo là một lần smoke trên CPU, cùng dataset/protocol/fingerprints ở trên.
Chi phí 419,709 ms là audit độc lập từ ratings, không đại diện cho thời gian D04
preprocessing bằng NumPy. Fit 0,704 ms chỉ bao gồm việc kiểm tra và ánh xạ count
đã được D04 chuẩn bị; chi phí tạo positive matrix và popularity thuộc pipeline.
Working artifact tại `artifacts/m01-final-vz5std3i/` được Git ignore.

### Findings

| Severity | Standards | Spec | Xử lý |
|---|---|---|---|
| Critical | 0 | 0 | — |
| High | 0 | 0 | — |
| Medium | Thiếu audit độc lập và test cô lập train | Hai khoảng trống bằng chứng tương ứng | Đã kiểm chứng thực tế như trên |
| Low | Thiếu tie tại ranh giới K, known user không có positive history, artifact hỏng | Thiếu kiểm tra exact Top-K và JSON/metadata hỏng | Đã bổ sung regression tests và golden Top-K |
| Low | State load tái lập count trước khi đối chiếu | JSON load so nội dung đã parse | Giữ format đơn giản; kiểm toàn bộ mapping/count và metadata. Không có checksum riêng của từng byte JSON, duplicate keys được parser chuẩn xử lý theo giá trị cuối |

**GO cho PR M01.** Không còn Critical/High findings. Artifact dùng JSON, kiểm tra
nội dung count và tương thích metadata qua helper chung. Tích hợp E01, benchmark
official, kiểm chứng độc lập của reviewer người thật và CI vẫn pending.

### Đối chiếu slide môn học

Đã đọc local `recommender-systems.pptx` của Xuan-Hieu Phan. Slides 4–6 phân biệt
rating prediction với Top-K ranking; POP áp dụng hướng ranking trực tiếp bằng
count. Slide cold-start (23/202) nêu gợi ý item phổ biến như một lựa chọn ban đầu;
slide long-tail (34/202) mô tả phân bố lượt rating lệch và tác động lên diversity.
Điều này giải thích việc dùng POP làm non-personalized baseline và cần đánh giá
coverage/novelty trong benchmark chung. Ngưỡng rating >=4 và warm cohort là quyết
định protocol của dự án. Slide không được đưa vào Git.

## Tests và human review

`tests/unit/test_pop.py` đối chiếu count từ toy interactions, raw IDs, zero-positive,
unknown IDs, invalid IDs, unfitted model, held-out independence, shared ranking
và save/load. Synthetic held-out positives kiểm tra count 0 không bị thay đổi.
Fingerprint/schema mismatch, state count sai và overwrite được kiểm tra riêng.
Kết quả final review local: 19 M01 unit tests pass, toàn bộ pytest 105 pass (23,52 s),
Ruff check và Git diff whitespace check pass. CI trên GitHub pending tại thời điểm review.
Các ID và ratings trong fixture do tác giả tạo cho unit test; kết quả smoke lấy từ
bundle thật. AI đề xuất adapter, artifact JSON, cách kiểm thử và method note.
AI đã thực hiện final review theo hai trục và tái lập smoke. TV1/independent
reviewer cần xác nhận công thức, unknown-user policy, artifact validation và
evidence trong PR. TV2 cần wiring E01.

## Tài liệu tham khảo

- Anelli, V. W. et al. (2022). *Top-N Recommendation Algorithms: A Quest for the
  State-of-the-Art*. UMAP 2022, Table 2 (MostPop), Sections 3–4 (evaluation).
  [DOI](https://doi.org/10.1145/3503252.3531292) · [paper](https://arxiv.org/abs/2203.01155).
- Abdollahpouri, H., Burke, R., & Mobasher, B. (2019). *Managing Popularity Bias
  in Recommender Systems with Personalized Re-ranking*. [Paper](https://arxiv.org/abs/1901.07555).
- Ji, Y. et al. (2023). *A Critical Study on Data Leakage in Recommender System
  Offline Evaluation*. Global timeline và nguy cơ leakage khi offline evaluation.
  [DOI](https://doi.org/10.1145/3569930).
- RecBole v1.2.0 (MIT): [Pop source](https://raw.githubusercontent.com/RUCAIBox/RecBole/v1.2.0/recbole/model/general_recommender/pop.py)
  và [version documentation](https://www.recbole.io/docs/v1.2.0/). Tham khảo cách
  đếm item interactions và score toàn cục. RecBole chuẩn hóa count theo max;
  M01 tự triển khai count nguyên từ `TrainBundle` và trả score count trực tiếp
  theo contract, không thêm dependency RecBole/PyTorch.
- [Course mapping](../11_references.md), `recommender-systems.pptx` slides 4–6,
  23 và 34 đã đối chiếu local như trên. Đọc toàn văn và xác nhận các nguồn paper
  bởi reviewer người thật còn pending.
