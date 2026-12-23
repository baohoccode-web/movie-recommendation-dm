# Content-A/B/C/D · Content-based Filtering (M02)

**Owner** TV1 · **Model ID** `content` · **Evidence lịch sử** Content-D release candidate, 22/12/2026.
TV1 đã duyệt Content-A (`b97dcb51c8e44e9c202698f7bb8dfd5ff1094402`),
Content-B (`6f6c25d179304b277ff8246b64b11046cd405d87`) và Content-C
(`ec8b69d099e98ae3d3223e1abfcc201090d3f642`).

**Sử dụng hiện hành.** Xem [Roadmap](../08_roles_and_roadmap.md#current-implementation-status) cho trạng thái adapter sau handover, [E01](e01.md) cho validation và [quality gates](../13_quality.md) cho kiểm tra theo task. Dùng lại prepared bundle tương thích theo [D04](../15_shared_data_contract.md) và evidence Content-A/B/C/D bên dưới.

## Tổng quan và cơ sở học thuật

Biểu diễn phim bằng các thể loại, tóm tắt sở thích của từng user bằng trung bình
vector genre của các phim được đánh giá tích cực trong train, rồi xếp hạng ứng
viên theo cosine similarity với profile đó. Thiết kế phù hợp với mục Content
trong [phương pháp đã duyệt](../04_methods.md) và D002/D014. Mục tiêu là so sánh
chất lượng Top-K giữa các phương pháp (RQ1), đánh giá giá trị nội dung khi ít
positive train (RQ3), coverage, novelty và chi phí (RQ4) theo cùng
[câu hỏi nghiên cứu](../02_research_questions.md) và [protocol](../06_evaluation.md).

- Lops, P., de Gemmis, M., & Semeraro, G. (2011). *Content-based Recommender
  Systems: State of the Art and Trends*. Recommender Systems Handbook, Ch. 3,
  §§3.2–3.3. Mô tả cách xây dựng prototype sở thích từ đặc trưng của item và
  đối sánh bằng cosine, cùng giới hạn về chất lượng metadata, over-specialization
  và user mới. [DOI (R9)](https://doi.org/10.1007/978-0-387-85820-3_3).
- Pazzani, M. J., & Billsus, D. (2007). *Content-Based Recommendation Systems*.
  The Adaptive Web, LNCS 4321, pp. 325–341, §§10.1–10.3, 10.5–10.6. Làm rõ
  biểu diễn thuộc tính, học profile từ phản hồi và so khớp vector. Trung bình
  positive trong thiết kế này là một prototype đơn giản lấy riêng tín hiệu
  thích từ lịch sử. [DOI](https://doi.org/10.1007/978-3-540-72079-9_10).
- Tài liệu scikit-learn xác nhận công thức tích vô hướng chuẩn hóa L2 và tính
  tương đương với dot product trên vector đơn vị. Content-B sẽ dùng NumPy có sẵn
  trong extra `pipeline`. [cosine_similarity](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.pairwise.cosine_similarity.html).

Hai chương sách cung cấp cơ sở phương pháp. Công thức cụ thể dưới đây xuất phát
từ D04 và protocol Top-K đã duyệt. Rating MovieLens là phản hồi tường minh, được chuyển
thành tín hiệu positive nhị phân cho bài toán implicit Top-K. Rating ≥ 4 có
trọng số bằng nhau. Phim chưa rating là phản hồi chưa biết.

## D04 và mô hình toán học

Dùng `load_train_bundle` từ `movie_rec.data.prepared_io` trên prepared bundle
đã có. Bảng dưới đây mô tả các field hiện có theo [D04](../15_shared_data_contract.md)
và `build_train` trong `src/movie_rec/data/preparation.py`.

| Field | Biểu diễn và vai trò |
|---|---|
| `item_genres` | $I\times G$, `uint8`, multi-hot theo `GENRE_LABELS` (G = 18), hàng theo internal item index |
| `user_genre_profiles` | $U\times G$, `float32`, trung bình genre từ positive train, hàng theo internal user index |
| `positive`, `activity["user_positive_count"]` | Binary CSR và số positive để đối chiếu công thức trong fixture |
| `mapping.users`, `mapping.items`, `catalog_ids` | Ánh xạ raw ID ↔ internal index và train catalog |
| `metadata`, `threshold` | Định danh bundle và ngưỡng positive của protocol (4) |
| `popularity` | Positive train count, được wrapper chung sử dụng khi fallback |

Gọi $U,I,G$ lần lượt là số user, item và genre. Với phim $i$, vector
$g_i\in\{0,1\}^G$ có phần tử $g_{ij}=1$ nếu phim có genre $j$.
Đặt $X=\texttt{train.positive}$, $H_u=\{i:X_{ui}=1\}$ và $n_u=|H_u|$.
Profile chưa chuẩn hóa là

$$
p_u=\begin{cases}
\dfrac{1}{n_u}\sum_{i\in H_u}g_i,&n_u>0,\\
0,&n_u=0.
\end{cases}
$$

D04 đã tính tử số bằng `positive.astype(float32) @ item_genres.astype(float32)`
và chia theo positive count với zero-row khi mẫu bằng 0. Adapter lấy trực tiếp
`user_genre_profiles`. Trung bình được tính trên multi-hot gốc, sau đó mới
chuẩn hóa L2 từng hàng của ma trận profile và item riêng biệt. Genre có giá trị
bằng tỷ lệ phim positive chứa genre đó, nên tổng các phần tử có thể lớn hơn 1.

Với $v\ne 0$, đặt $\widehat{v}=v/\|v\|_2$ và giữ hàng zero nếu $v=0$.
Cho ứng viên $i\in C_u$ có $\|g_i\|_2>0$ và $\|p_u\|_2>0$,

$$
s(u,i)=\frac{p_u^\top g_i}{\|p_u\|_2\|g_i\|_2}
      =\widehat{p}_u^\top\widehat{g}_i\in[0,1].
$$

Các vector không âm nên cosine không âm, điểm bằng 1 khi hai vector cùng
hướng. Chuẩn L2 giảm ảnh hưởng của độ dài vector lên điểm, đồng thời giữ
hướng sở thích của user. Với một user có positive, dùng tổng thay trung bình
cũng cho cùng cosine, nhưng trung bình diễn giải rõ và có sẵn trong D04.
Chuẩn hóa từng phim *trước* khi tính trung bình sẽ đổi trọng số đóng góp của
phim đa thể loại và không còn đúng profile đã duyệt. Rating-weighted, recency
weighting hoặc genre weighting theo độ hiếm là các biến thể có thể làm đổi
ranking. Chọn mean multi-hot và cosine, giữ mỗi genre trọng số 1, mỗi positive
có cùng trọng số, đủ cho đối chứng đơn giản và không cần tuning.

## Adapter, scoring và fallback

Adapter `ContentBased` trong `src/movie_rec/models/content.py` triển khai D04
`Recommender`. `model_id="content"`, `model_version="1"` và
`ModelCapabilities(supports_zero_positive_items=True)` vì vector genre cho
phép score cả phim có 0 positive train nhưng thuộc catalog train.

- Chỉ fit từ `TrainBundle`, giữ mapping và hai ma trận normalized trên CPU
  (`float64`, copy khi chuẩn hóa). Không cập nhật profile theo validation,
  kể cả khi evaluator sử dụng validation observations để lọc tại test.
- `score(user_id, candidate_ids)` nhận raw integer IDs, trả mapping raw item ID
  → float hữu hạn. Kiểm tra kiểu ID như ItemCF, encode theo mapping D04 và
  bỏ sentinel `-1` trước khi index. User unknown, profile zero hoặc candidate
  list rỗng trả `{}`. Omit item unknown hay item có vector genre zero vì cosine
  không xác định khi norm bằng 0. Lỗi sử dụng trước fit hoặc dữ liệu không hợp
  lệ báo lỗi theo contract.
- Nếu hai vector có norm dương nhưng không có genre giao nhau, cosine bằng 0
  là điểm hợp lệ và vẫn trả key. Kể cả toàn bộ candidate có cosine 0, các điểm
  bằng nhau được xếp raw movie ID tăng dần. Đây là lựa chọn giữ đúng độ tương
  đồng của content và phân biệt score 0 với thiếu thông tin.
- E01 xây $C_u$ từ toàn bộ catalog train trừ mọi prior ratings (cả rating
  thấp). Adapter chỉ score danh sách được truyền vào. D04
  `recommend_with_fallback` xếp score giảm, raw movie ID tăng khi bằng điểm,
  rồi nối các candidate thiếu score theo positive train count giảm và raw ID
  tăng nếu thiếu K. Không trộn popularity vào cosine. User zero-positive
  hoặc unknown nằm ngoài primary warm cohort và wrapper vẫn áp dụng quy tắc
  eligibility hiện có. Nếu profile zero ở một user eligible (ví dụ thiếu
  genre trong fixture), wrapper fallback cho toàn bộ Top-K.

Pseudocode trên các internal indices đã xác thực.

```text
fit(train):
    metadata = ModelArtifactMetadata.from_train("content", "1", train)
    mapping = train.mapping
    check feature shapes and finite, nonnegative values
    items = L2_normalize_rows(train.item_genres copied as float64)
    profiles = L2_normalize_rows(train.user_genre_profiles copied as float64)
    # divide only where norm > 0; keep zero rows

score(raw_user, raw_candidates):
    require fitted state and integer IDs
    u = mapping.users.encode(raw_user)
    if u == -1 or profiles[u] is zero or raw_candidates is empty: return {}
    J = mapping.items.encode(raw_candidates)
    retain known candidates with nonzero items[J] (mask sentinel first)
    scores = clip(items[J] @ profiles[u], 0, 1)  # roundoff only
    return {raw_candidate: score for retained candidates}
    # shared wrapper ranks and applies fallback
```

## Configuration, checkpoint và độ phức tạp

Giữ model config hiện có `configs/models/content.json` với `id="content"`
và `params={"features": ["genres"]}`. Constructor tương thích
`ContentBased(**params)` của runner và chỉ chấp nhận danh sách feature này.
CPU, chuẩn hóa L2 và trọng số đồng nhất là thiết kế cố định. Không có seed,
learning rate, số neighbor hoặc hyperparameter cần tìm kiếm. K và threshold
lấy từ protocol, không cấu hình riêng cho model. Một cấu hình deterministic
cho validation khi tới giai đoạn được ủy quyền.

Checkpoint trong thư mục artifact mới hoặc rỗng gồm `content_state.npz` (hai
ma trận numeric normalized `items`, `profiles` theo đúng axes D04 và cấu hình
`features=["genres"]`) và
`model_metadata.json` (model ID/version, contract version và bundle metadata).
`save` ghi state và sidecar theo convention hiện có. `load(directory, train)`
gọi `ModelArtifactMetadata.load_for_train` trước khi đọc state, lấy mapping từ
train tương thích, kiểm tra shape và giá trị hữu hạn, khôi phục cùng score và
capability. Hàng zero được nhận biết ngay từ state, không cần lưu mask riêng.
Config đã được runner ghi trong `config.json` của run.

Fit adapter có thời gian và bộ nhớ state $O((U+I)G)$, tận dụng profile mà D04
đã tính từ $P$ positive pairs với chi phí $O(PG)$ ở data preparation. Với $M$
candidate, phép tính điểm theo vector hóa tốn $O(MG)$ và workspace tối đa
$O(MG)$, thêm chi phí encode ID $O(\log U+M\log I)$ và xếp hạng của wrapper
$O(M\log M)$. Không cần ma trận dense $U\times I$ hoặc $I\times I$. Với G = 18
và cỡ MovieLens 1M (khoảng 6.000 user và 4.000 phim), hai ma trận float64
tốn khoảng 1,4 MiB, chưa gồm train bundle và workspace. Đây là ước lượng lý
thuyết, đủ căn cứ chọn CPU để kiểm chứng hiệu năng ở Content-C.

## Acceptance criteria cho Content-B/C

Fixture tính tay trình bày ba chiều theo thứ tự Action, Drama, Comedy, các
chiều còn lại bằng 0. Khi tạo fixture, tra vị trí cột theo `GENRE_LABELS`.
User raw ID 10 đã rating phim 10 (Action, 5), phim 20 (Action|Drama, 4), phim
30 (Comedy, 2). Profile phải là $(1,1/2,0)$, norm $\sqrt{5}/2$.
Các phim ứng viên đều thuộc train catalog do user khác đã rating.

| Raw item ID | Genre | Cosine kỳ vọng |
|---|---|---|
| 101, 102 | Action, Drama | $3/\sqrt{10}\approx0.948683$ |
| 205 (zero-positive train) | Action | $2/\sqrt5\approx0.894427$ |
| 309 | Drama | $1/\sqrt5\approx0.447214$ |
| 400, 401 | Comedy | $0$ |

Xếp hạng đầy đủ phải là `(101, 102, 205, 309, 400, 401)` với 6 score được
hỗ trợ. Tạo zero-positive item 205 bằng rating thấp của user khác.

| Giai đoạn | Kiểm thử và tiêu chí đạt |
|---|---|
| B | Dùng `build_train` với fixture nhỏ, kiểm tra profile theo công thức tính tay, rating thấp bị loại khỏi profile, một positive có cosine 1 với phim cùng genre. Kiểm tra dữ liệu D04 không bị thay đổi bởi fit. |
| B | Đối chiếu cosine với bảng trên (sai số tuyệt đối `1e-7`), score hữu hạn trong [0,1], tie theo raw ID, kể cả khi toàn bộ score bằng 0. Candidate raw ID không liên tiếp, đảo thứ tự input, bỏ ID unknown và không trả key ngoài candidate. |
| B | Direct score của user có toàn rating thấp, user unknown và candidate list rỗng trả `{}`. Fixture vector genre zero kiểm tra omit score, không NaN; user có positive nhưng profile zero chỉ là tình huống giả lập thiếu genre. |
| B | Dùng fixture tổng hợp riêng với 3 candidates (101,102,205) có counts (0,2,2). Profile zero của user eligible khiến K=2 trả (102,205), fallback count 2, unsupported count 3. Với profile khác zero nhưng chỉ 101 có genre, K=2 trả (101,102), fallback count 1. Kiểm tra coverage và eligibility của user zero-positive. |
| B | Save/load thông thường với cùng train bundle cho score, ranking và capability tương đương. Metadata từ bundle khác phải bị từ chối theo D04. |
| C | E01 chạy end-to-end validation trên prepared fixture, dùng shared cohort và all-prior filter loại cả low-rated item. Kiểm tra tie, zero-positive item được score, phim duy nhất và độ dài min(K, số candidates), metrics và fallback counts khớp tính tay. |
| C | Một smoke run CPU trên prepared ML1M khi được ủy quyền, ghi thời gian fit/scoring và xác nhận chi phí phù hợp kích thước dataset. |

## Kế hoạch E01 và tái lập

- Content-B đã triển khai adapter và unit tests theo bảng trên bằng fixture
  synthetic tạo qua D04. Content-C tái sử dụng prepared bundle local tương thích.
- Content-C đã đăng ký `content: (ContentBased, ContentBased.model_version)` vào
  `MODELS` của `src/movie_rec/experiments/runner.py`. Benchmark JSON đã có
  `content`; CLI lấy lựa chọn model từ registry. Cập nhật kiểm tra registry và
  thêm case synthetic validation theo `tests/integration/test_e01_adapters.py`.
  Fixture E01 hiện có toàn genre Action, user 10 ứng viên (300,400), cả hai
  cosine 1 và 400 zero-positive. Thứ tự (300,400), fallback 0, với relevant
  `{300}` thì Precision@K=1/K, Recall@K=NDCG@K=1 cho K=5/10/20.
- Để tái lập preliminary validation trên dữ liệu đã chuẩn bị, dùng
  lệnh `uv run --locked --extra pipeline python -m movie_rec.evaluation data/processed/ml1m/warm_topk_v1 --model content`.
  E01 quản lý shared candidate/cohort và metrics (NDCG@10 chính, Precision,
  Recall, coverage, novelty D015, diagnostics) cùng run artifact và checkpoint.
  Ghi commit, resolved config, bundle/split fingerprints, dependency versions,
  CPU, timing, kết quả validation và review của nhóm. Protocol `warm_topk_dev70_v1`
  chỉ dùng cho development sensitivity nếu cần theo kế hoạch chung.
- Content-D hoàn thiện note bằng evidence thật, chạy regression phù hợp, PR/CI
  và bàn giao theo [roadmap](../08_roles_and_roadmap.md). X01 khóa cấu hình dựa
  trên validation, test chỉ qua E01 frozen run được PM phê duyệt, giữ train-only
  fit. Tuân thủ các [yêu cầu E01](e01.md) và [quality gates](../13_quality.md).

## Hạn chế dự kiến

- Chỉ 18 genre, nhiều phim có vector giống nhau nên dễ đồng điểm và raw ID
  tie-break có thể ảnh hưởng kết quả. Không phân biệt sắc thái, chất lượng,
  diễn viên hoặc đạo diễn trong cùng genre.
- Profile trung bình có thể làm mờ nhiều nhóm sở thích khác nhau, thiên về genre
  user đã thích (over-specialization), bỏ qua thay đổi sở thích theo thời gian
  và cường độ rating. Profile từ ít positive có thể thiếu đại diện.
- User không có thông tin sở thích cần fallback ngoài warm cohort; item có
  genre vẫn score được dù chưa có positive train, nhưng phim ngoài train
  catalog thuộc cold-item protocol riêng. Chất lượng và coverage thực tế cần
  được đánh giá trên cùng cohort trước khi kết luận.

## Kết quả Content-B

`ContentBased.fit` lấy trực tiếp hai ma trận D04, chuẩn hóa L2 theo hàng trên
bản sao float64. `score` lọc sentinel unknown và các vector có norm zero,
tính dot product trên candidate indices rồi decode raw IDs. Các score zero
hợp lệ vẫn được giữ trong mapping. Wrapper D04 chịu trách nhiệm ranking và
fallback. Checkpoint dùng NPZ và sidecar D04, khôi phục cùng điểm số và ranking.

Kiểm tra với fixture synthetic trong `tests/unit/test_content.py` xác
nhận công thức tính tay, multi-hot profile, dữ liệu train được bảo toàn, ID
alignment, score zero, missing genre, fallback counts/coverage, cấu hình hợp lệ
và round-trip checkpoint với metadata tương thích. Môi trường local Python
3.12.16, NumPy 2.5.5, pytest 9.2.0, Ruff 0.17.8.

```powershell
.venv/Scripts/python.exe -m pytest tests/unit/test_content.py tests/unit/test_ranking.py --basetemp artifacts/content-b-pytest-final -o cache_dir=artifacts/content-b-pytest-cache
.venv/Scripts/ruff.exe check src/movie_rec/models/content.py tests/unit/test_content.py
```

Kết quả 12 tests pass (7 Content, 5 ranking), Ruff pass. Cache pytest được đặt
trong artifacts để tránh cảnh báo quyền ghi cache mặc định trên Windows.
Các test này chỉ dùng dữ liệu giả lập.

## Kết quả Content-C

### Tích hợp E01

Runtime registry hỗ trợ `content` v1 bên cạnh `pop`, `itemcf` và `usercf`.
`tests/integration/test_e01_adapters.py` kiểm chứng cả bốn adapter với prepared
fixture tổng hợp, gồm validation, candidate filtering (cả rating thấp),
checkpoint round-trip, fallback/metrics và frozen test tổng hợp. Content
score cả candidate zero-positive, cosine 1 với genre khớp hoàn toàn, và
fallback count 0 ở cả validation lẫn synthetic test.

| Kiểm tra | Kết quả |
|---|---|
| Content unit tests | 7/7 pass |
| Ranking unit tests | 5/5 pass |
| E01 adapter integration | 4/4 pass |
| E01 evaluator integration | 33/33 pass |
| Ruff trên các file Python liên quan | Pass |

Lượt pytest đầu có 46 pass, 3 lỗi frozen adapter do giới hạn đường dẫn dài
trên Windows (ItemCF, Content, UserCF). Chạy lại nhóm 4 adapter với basetemp
ngắn `artifacts/c3` cho 4 pass. Tổng cộng 49 test khác nhau đã đạt.

### Smoke MovieLens 1M

Dùng prepared bundle `warm_topk_v1`, fingerprint
`515f4540dd4f562784b410c8423befa2b8d0a2565d3a4790b35db1795a30cf9c`, train
split `9c660c3df74e284309999cbcfe3627bf32d7b472a9b612f28bd433a4cc190c3f`.
Kích thước `item_genres=(3662, 18)`, `user_genre_profiles=(5400, 18)`.
Có 193 item zero-positive, 0 item zero-genre, 4 user profile zero. Bốn user
này trả mapping rỗng khi score trực tiếp và đều ngoài eligible validation cohort.

Chọn ba user eligible có positive train count nhỏ nhất, trung vị theo thứ tự
và lớn nhất. Kết quả Top-20 trên candidate pool của validation:

| Positive train | Candidates | Supported | Cosine 0 | Top-20 | Fallback |
|---:|---:|---:|---:|---:|---:|
| 1 | 3658 | 3658 | 2507 | 20 | 0 |
| 103 | 3533 | 3533 | 148 | 20 | 0 |
| 1209 | 2255 | 2255 | 0 | 20 | 0 |

Cả ba pool chứa 193 phim zero-positive. Tất cả score hữu hạn trong [0,1],
Top-20 đúng candidates, duy nhất, loại mọi prior ratings và trùng hoàn toàn
score/ranking sau save/load. Fit 0.002608 s, checkpoint 374650 bytes (~366 KiB),
tổng thời gian recommend ba user 0.049858 s (~16.6 ms/user). Smoke evidence
local tại `artifacts/content-c-smoke/20261221T165709Z-011efe52/summary.json`.

### Preliminary validation (21/12/2026)

Một lượt chạy E01 primary trên CPU với `features=["genres"]`, train-only fit.
Dưới đây là macro averages từ `metrics.json`, làm tròn 6 chữ số thập phân.

| K | Precision | Recall | NDCG | Novelty (bit) | Catalog coverage trước/sau fallback |
|---:|---:|---:|---:|---:|---:|
| 5 | 0.011789 | 0.002430 | 0.013075 | 13.377985 | 0.078646 |
| 10 | 0.010772 | 0.006066 | 0.012741 | 13.600307 | 0.133534 |
| 20 | 0.011687 | 0.010191 | 0.014284 | 13.458876 | 0.204806 |

Ở cả ba K, evaluated/eligible users = 492/492, supported candidates =
1,680,231/1,680,231, unsupported candidates = 0, candidate score coverage = 1.0,
users with fallback = 0, fallback rate = 0, fallback recommendations = 0.
Số model recommendations lần lượt 2460, 4920, 9840. Distinct recommended items
lần lượt 288, 489, 750 trên catalog 3662. Fit 0.003878 s, recommendation toàn
cohort 10.086772 s, tổng evaluation 11.208204 s, checkpoint 374650 bytes.
Chi phí như trên đáp ứng phạm vi MovieLens 1M.

Artifact E01 local `artifacts/ml1m/warm_topk_v1/content/20261221T165727Z-932d651ef61b/`
chứa `config.json`, `metrics.json`, `per_user.parquet`, `checkpoint/`,
`logs/timing.json` và `manifest.json`. Môi trường Windows 11, Intel64 Family 6
Model 186 Stepping 2, Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.2,
PyArrow 26.0.1. Code lúc chạy gồm commit Content-B
`6f6c25d179304b277ff8246b64b11046cd405d87` với thay đổi registry Content-C,
source hash `ae3a8de89ea01cd89f1993f3fa4b71a5d2f820222d8d23259df1a6b07ae2f883`.
Manifest lưu đầy đủ provenance và lock hash. Run được giữ ở trạng thái
preliminary validation, chưa freeze. Không dùng kết quả để điều chỉnh thuật
toán hoặc cấu hình. Official X01 và real test chưa chạy.

**Hạn chế quan sát được.** NDCG@10 khoảng 0.012741 và Recall@10 khoảng 0.006066,
chất lượng ranking còn thấp trên cohort này. Với user có một positive trong
smoke, 2507/3658 ứng viên đồng điểm 0; biểu diễn genre ít chiều dẫn tới nhiều
tie mà raw ID quyết định thứ tự. Catalog coverage @10 là 13.35% dù candidate
score coverage 100%. Primary validation chỉ gồm 492/1134 user có event trong
partition, cần giữ giới hạn warm cohort khi diễn giải. Đây là evidence ban
đầu cho phân tích ở các giai đoạn sau.

### Tái lập Content-C

Từ repo root, dùng môi trường hiện có và prepared bundle tương thích. Chọn
thư mục basetemp ngắn, riêng cho lượt test trên Windows.

```powershell
.venv/Scripts/python.exe -m pytest tests/unit/test_content.py tests/unit/test_ranking.py tests/integration/test_e01_adapters.py tests/integration/test_evaluator.py --basetemp artifacts/c3 -o cache_dir=artifacts/content-c-pytest-cache
.venv/Scripts/ruff.exe check src/movie_rec/models/content.py src/movie_rec/experiments/runner.py tests/unit/test_content.py tests/integration/test_e01_adapters.py
git diff --check
# Only run validation when authorized for a new run.
.venv/Scripts/python.exe -m movie_rec.evaluation data/processed/ml1m/warm_topk_v1 --model content
```

Smoke tái lập bằng đoạn Python sau, chỉ đọc train và validation của primary.
Thời gian đo fit, checkpoint và một lượt recommend ba user, sau đó kiểm tra
round-trip trên cùng candidates.

```python
from pathlib import Path
from time import perf_counter
from uuid import uuid4
import numpy as np
from movie_rec.data.prepared_io import load_train_bundle, load_evaluation_bundle
from movie_rec.evaluation.recommendation import recommend_with_fallback
from movie_rec.experiments.artifacts import read
from movie_rec.models.content import ContentBased

path = Path("data/processed/ml1m/warm_topk_v1")
train = load_train_bundle(path)
validation = load_evaluation_bundle(path, "validation")
print(train.item_genres.shape, train.user_genre_profiles.shape)
model = ContentBased(**read(Path("configs/models/content.json"))["params"])
start = perf_counter()
model.fit(train)
print("fit_seconds", perf_counter() - start)
checkpoint = Path("artifacts/content-c-smoke") / uuid4().hex[:8] / "checkpoint"
model.save(checkpoint)
print("checkpoint_bytes", sum(p.stat().st_size for p in checkpoint.iterdir()))
restored = ContentBased.load(checkpoint, train)
eligible = validation.eligible_users
counts = train.activity["user_positive_count"]
ordered = eligible[np.argsort(counts[eligible], kind="stable")]
users = train.mapping.users.decode(ordered[[0, len(ordered) // 2, -1]]).tolist()
start = perf_counter()
results = [recommend_with_fallback(train, validation, model, u, 20) for u in users]
print("recommendation_seconds", perf_counter() - start)
for user, result in zip(users, results, strict=True):
    candidates = validation.candidate_ids(user)
    scores = model.score(user, candidates)
    assert scores == restored.score(user, candidates)
    assert all(np.isfinite(s) and 0 <= s <= 1 for s in scores.values())
    assert set(scores) <= set(candidates)
    assert not set(result.item_ids) & set(validation.prior_observed_ids(user))
    assert result == recommend_with_fallback(train, validation, restored, user, 20)
    print(result.candidate_count, result.supported_candidate_count, result.fallback_count)
```

## Bàn giao Content-D (22/12/2026)

Review diff từ `origin/main` (`f328a38870f244d2eea5034ccfe88b8f6a378739`)
xác nhận cosine theo profile positive train đã duyệt, mapping raw ID của D04,
khai báo zero-positive capability, score 0 hợp lệ, omit cosine không xác định,
shared fallback và checkpoint tương thích. E01 đăng ký Content v1 cùng ba
adapter đã merge. Công thức, cấu hình, data contract, protocol và evaluator giữ
nguyên. Evidence Content-B/C xác nhận round-trip và đúng prior filtering;
Content-C giữ kết quả preliminary validation ở trạng thái chưa freeze.

Regression trên Windows/Python 3.12.16:

```powershell
.venv/Scripts/python.exe -m pytest --basetemp artifacts/d4 -o cache_dir=artifacts/content-d-pytest-cache
.venv/Scripts/ruff.exe check .
uv lock --check
git diff --check origin/main
```

Toàn bộ 359 test đạt trong 69.80 s, Ruff đạt, lockfile hợp lệ (67 packages).
Synthetic test workflow và các kiểm tra contract/evaluator hiện có đều đạt.
Content-D tái sử dụng evidence Content-A/B/C và giữ nguyên preliminary metrics,
không chạy lại validation, benchmark hoặc truy cập nhãn test thực tế.

AI hỗ trợ nghiên cứu Content-A, triển khai và test Content-B, đăng ký adapter,
kiểm chứng smoke và ghi evidence Content-C, cùng review diff và regression
Content-D. TV1 đã phê duyệt Content-A/B/C. Reviewer độc lập và TV1 xem xét
merge theo quy trình nhóm sau CI. Tất cả checkpoint và run artifacts giữ local.
