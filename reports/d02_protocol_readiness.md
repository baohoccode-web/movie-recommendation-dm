# D02 — Final review & protocol readiness

**TV1 • 19/12/2026 • MovieLens 1M • Pending human review**

## 1. Kết luận

**GO có điều kiện cho D03 về mặt kỹ thuật; NO-GO khóa protocol trước khi nhóm xác nhận phạm vi warm returning users.** D01 và D02 đã được xác minh trên archive chính thức. Không phát hiện lỗi Critical còn mở. Global Temporal Split khả thi về thời gian và candidate pool. Tuy nhiên, 492 eligible validation users chỉ đại diện cho nhóm quay lại đánh giá trong validation và có history/relevance hợp lệ. Nhóm này nghiêng rõ về user hoạt động nhiều và có rating gần cutoff; không đại diện cho toàn bộ train population.

Đề xuất giữ **global temporal 80/10/10, rating ≥4, full ranking, warm returning-user primary** ở trạng thái proposed. Chọn một sensitivity cutoff 70/20 trong development trước test cutoff để khảo sát độ nhạy nếu nhóm có ngân sách, báo cáo cold-start riêng. Cần human review trước khi triển khai D03 hoặc khóa protocol. Chưa có model performance.

## 2. Phạm vi source audit và findings

Source audit thực hiện hai hướng (standards và spec), từ revision `6dd28b1` qua commit D01 `a24f0b2` đến working tree D02. Đọc code, tests, contract, D01/D02 report, config và lock. Các số liệu bên dưới lấy từ [readiness JSON](d02_protocol_readiness.json), [EDA summary](d02_ml1m_summary.json) sau rerun. Các bản sửa nằm trong working tree chờ review.

| Mức | Finding và bằng chứng | Trạng thái |
|---|---|---|
| Critical | Không có lỗi Critical được phát hiện trong phạm vi D01/D02. | Không có blocker về tính đúng của dataset đã xác minh |
| High | Selection bias: chỉ 492/5.396 train-positive users eligible (9,12%); 611/1.134 validation users cold, tạo 76,16% validation events. Train-activity và recency của cohort lệch rõ (phần 4). | Mở, cần nhóm xác nhận interpretation và primary/sensitivity scope |
| High | [D01 acquisition](../src/movie_rec/data/acquisition.py): raw thay đổi kèm manifest tính lại có thể vượt qua kiểm tra local dù archive đúng publisher. | Đã sửa: SHA-256 từng raw source phải khớp member ZIP đã xác minh. Regression test ký lại manifest trên fixture thất bại đúng kỳ vọng. Raw thật khớp cả archive và manifest |
| Medium | [Temporal split](../src/movie_rec/data/eda_temporal.py): binary float có thể làm `ceil` dư một event. Trong per-user development split, sửa exact ratio 8/9 chuyển 139 events từ train sang val, từ 808.784/91.405 thành 808.645/91.544. | Đã sửa bằng phân số chính xác, cập nhật thống kê/report. Global cutoffs, draft train và fixed test audit giữ nguyên |
| Medium | Exclusion breakdown và representativeness trước đây chưa có đủ. `seen_positive_pairs_excluded` đếm rows trùng trong fixture thay vì distinct pairs. | Đã bổ sung set-based audit và deduplicate warm positive pairs trước seen exclusion. Real release không có duplicate pairs. Regression tests bao phủ toàn bộ lý do |
| Medium | Provenance trước đây chỉ ghi HEAD (D01 base) dù D02 chưa commit; CI cài dependency floating và chưa có synthetic end-to-end D01→D02. | Đã ghi source/config/lock/PNG hashes, CI dùng `uv==0.13.13` và `--locked`, thêm integration test. Locked environment local và notebook đã được kiểm tra |
| Medium | D03 mapping chính thức, feature fitting và negative sampler chưa tồn tại. Dataset audit chứng minh train-only inputs và thống kê, chưa chứng minh code tương lai không leakage. | Mở, test/gates cần đưa vào D03 sau approval |
| Low | Full-catalog và FP-Growth coverage denominator cần diễn đạt chính xác; per-user comparison cần đếm cả timestamp trùng. | Đã sửa [báo cáo EDA](d02_ml1m.md), ghi strict-before và shared timestamps; backlog D02/D03 cần PM xác nhận |
| Low | Figure generation ghi từng file trước summary. Nếu process bị gián đoạn, có thể để lại bộ output chưa đồng bộ. | Hash từng hình trong summary cho phép phát hiện lỗi; lần chạy cuối đủ 10 PNG và tái lập byte-identical. |

Các finding High/Medium về code đã có bản sửa tối thiểu và regression tests; không đổi schema, cutoff chính thức hoặc protocol config. D01 source review và D02 spec review không phát hiện model fitting/test-based tuning. D01 dataset MD5 official và release usage terms đã xác minh trong [D01](../docs/03_datasets.md). D02 phương pháp lấy mẫu, bins, ngưỡng và official release counts là các hằng số hoặc tham số khảo sát có chủ đích. Các kết quả số được tính từ source data, generated JSON và phép tính kiểm chứng độc lập.

## 3. Nguồn thật, công thức và mẫu số

- Archive SHA-256 `a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20`. Revalidation D01 PASS (publisher MD5 + file inventory + archive member digest + validation); toàn bộ source hash và validation report trùng prior D02. Không sửa raw data.
- `verify_raw_rows` đối chiếu từng dòng rating/movie với tuple đã parse và toàn bộ user catalog ID bằng đọc file Python. 1.000.209 ratings, 3.883 movie rows, 6.040 user IDs khớp. User zip-code/demographics không đưa vào EDA output.
- [eda_math_audit.py](../src/movie_rec/data/eda_math_audit.py) độc lập tái tính 3.876 scalar values (counts, bins, quantiles, matrix cells, genres, temporal, positive coverage, method statistics, candidate sets) bằng Counter/set, thống kê Python và sample RNG cũ. Tất cả PASS; dùng sai số số thực `1e-9` cho phép tính floating point. Rerun toàn bộ CLI và notebook cho kết quả descriptive/aggregate khớp; Markdown được đối chiếu JSON, các số trong bảng static là số liệu làm tròn của kết quả đo.
- Mọi field `descriptive_full`, `development_train`, `sparsity_sample`, source files, D01 validation, global validation và fixed-test feasibility không thay đổi so với prior summary. Chỉ per-user comparison đổi do exact cutoff; xuất thêm provenance và shared timestamp statistics.

### Công thức kiểm chứng

| Phạm vi | Observed pairs | U × I (mẫu số) | Density | Sparsity |
|---|---:|---:|---:|---:|
| Full catalog (kể 177 unrated movies) | 1.000.209 | 6.040 × 3.883 = 23.453.320 | 4,26468% | 95,73532% |
| Rated-only full | 1.000.209 | 6.040 × 3.706 = 22.384.240 | 4,46836% | 95,53164% |
| Global draft train (all observations) | 800.168 | 5.400 × 3.662 = 19.774.800 | 4,04640% | 95,95360% |
| Global draft train (positive ≥4) | 463.021 | 5.400 × 3.662 = 19.774.800 | 2,34147% | 97,65853% |

Density = số cặp `(user,item)` duy nhất / (U×I), sparsity = 1 − density. 1.000.209 unique pairs = số rating rows vì D01 không có duplicate user-item pairs. Positive threshold 3/4/5 giữ nguyên mẫu số theo scope, không bỏ zero-positive users/items khi tính density.

Gini code gốc dùng count vector tăng dần $G=2\sum_{i=1}^{n}i x_{(i)}/(n\sum x)-(n+1)/n$. Checker độc lập tính diện tích Lorenz bằng tổng tích lũy $S_i=\sum_{j\le i}x_{(j)}$, $G=1-(2\sum_i S_i-S_n)/(nS_n)$. Hai cách khớp, không cần dựng dense matrix. Toy `[0,1,3]` cho 0,5 và uniform counts cho 0; mẫu số bằng 0 trả null.

| Count vector | n | Tổng count | Gini |
|---|---:|---:|---:|
| Full catalog rating counts | 3.883 | 1.000.209 | 0,6502651 |
| Full rated items | 3.706 | 1.000.209 | 0,6335616 |
| Draft train catalog all rating counts | 3.662 | 800.168 | 0,6375127 |
| Draft train catalog positive counts | 3.662 | 463.021 | 0,7157543 |

### Kiểm tra mẫu số theo nhóm thống kê

| Thống kê | Mẫu số, phạm vi và đơn vị |
|---|---|
| Rating distribution, mean, SD | Số rows trong scope; SD population `ddof=0`, quantiles linear rank `(n−1)p`. Entity mean/bias/proportion tính từng entity có ratings rồi macro distribution; user/movie activity tính cả entities trong catalog (movie zero counts gồm 177 unrated). |
| Positive threshold | Positive unique pairs / rating rows để tính retention, / U×I để tính density, distinct positive users/items / U/I để tính coverage. Full 6.040/3.883; train 5.400/3.662; không drop zero-positive. |
| Popularity và Top p% | `ceil(p×I/100)` items theo count, numerator là tổng count của head; denominator toàn bộ count trong cùng vector. Catalog và rated-only phân biệt rõ; 20% full catalog là 777 items, 66,68% ratings. |
| Genre, year, diversity | Genre count mẫu số movie catalog; mỗi movie có thể nhiều tags; cooccurrence đếm movie có cả hai nhãn. Rating mean/proportion theo genre assignment (một event đóng góp cho từng tag); share user lấy từng user's tag counts / total tag assignments rồi macro qua rated users. Entropy bits $-\sum p\log_2p$. Year lấy `(YYYY)` cuối title. |
| Temporal | Monthly event counts, unique active user/item trong tháng UTC; mean/positive fraction theo monthly event count. Timestamp tie counts tính theo groups và events trong group, phân biệt `(user,timestamp)`. |
| ItemCF/EASE | 256 train items lấy đều không hoàn lại seed 42; 32.640 unordered pairs = C(256,2), co-rating/positive overlap = số users chung; sampled Gram density là nonzero share của các off-diagonal pairs mẫu. Memory tính I²×bytes / 2²⁰ (MiB), estimate, chưa đo peak RAM. |
| FP-Growth | Basket size thống kê trên 5.400 train users (4 empty), support singleton = user frequency / 5.400. Coverage có ít nhất một frequent singleton / 5.396 positive users; upper bound, chưa đo rule coverage. Tổng C(basket,k) là occurrences, không phải distinct mined patterns. |
| BPR/LightGCN | Negative pool = train catalog − unique train seen items (mọi rating). Graph positive unique edges / (5.400×3.662); adjacency symmetric có 2×edges, isolated nodes trên all observed train axes. |
| Sparsity sample | 240 users × 240 catalog items seed 42, nhóm tối đa 20×20; observed cell count / số cells block. Mẫu 2.276 events, không xuất raw IDs. |
| Feasibility | Cold/new fractions theo distinct active users/items trong partition; eligibility fraction theo từng population được ghi rõ. Relevant là unique eligible positive item/user intersect candidate set; candidate size = distinct train item catalog − unique prior seen items thuộc catalog. |

## 4. Global Temporal Split — representativeness và exclusion funnel

Dùng config dự kiến 80/10/10; draft train có 800.168 ratings, 5.400 users (5.396 positive users), 3.662 items. Cutoff 80% `2000-12-02T14:52:18Z` (4 rows cùng timestamp). Fixed development end `2000-12-29T23:43:34Z` (1 row), 900.189 events. Validation 100.021 events, 1.134 unique users. Tất cả timestamp ties ở cùng phía; không overlap train/val timestamps.

### Exclusion reasons, đầy đủ và loại trừ lẫn nhau

Universe là 6.011 user xuất hiện trong train hoặc validation. Funnel xét theo thứ tự dưới đây, mỗi user được gán đúng một lý do đầu tiên. Tỷ lệ trong bảng chỉ dùng 1.134 active validation users làm mẫu số; train-only users ghi riêng. Positive pairs là unique user-item pairs với rating ≥4.

| Lý do | Users | Validation events | Val positive pairs |
|---|---:|---:|---:|
| Có train history, không có event trong validation | 4.877 | 0 | 0 |
| Cold user, không có bất kỳ train rating | 611 | 76.177 | 45.160 |
| Có train rating, không có train positive | 0 | 0 | 0 |
| Có train positive, không có validation positive | 31 | 97 | 0 |
| Có validation positive, tất cả item ngoài train catalog | 0 | 0 | 0 |
| Positive item trong catalog nhưng tất cả đã seen prior | 0 | 0 | 0 |
| **Eligible** | **492** | **23.747** | **12.649** |
| Total (train hoặc validation) | 6.011 | 100.021 | 57.809 |

- Trong 1.134 active validation users, 642 bị loại, 611 cold (53,88%) và 31 thiếu validation positive (2,73%). Trong 523 warm observed validation users, 492 eligible (94,07%). Bốn zero-positive train users đều không có val events.
- Eligible = 43,39% active validation users, 9,12% train-positive users, 8,18% development users. Họ tạo 23,74% validation events. Cold users tạo 76,16% validation events. Train-positive users không eligible = 4.904 (4.873 không có val event + 31 không có val positive).
- Pair funnel: 57.809 validation positive pairs → 12.649 của users có train-positive history → 12.648 có item trong train catalog (1 pair cold item) → 12.648 relevant (0 seen prior). Relevant giữ 21,88% tất cả validation positives. D01 đảm bảo user-item globally unique, nhưng fixture kiểm tra đúng seen filtering kể cả low rating hoặc repeat pair.

### Train activity và recency (đại diện)

Tất cả đặc trưng lịch sử trong bảng tính **train-only**. Đối chiếu eligible với all train-positive units và nhóm train-positive không eligible (disjoint). Recency là số ngày từ last train rating của user đến train cutoff; median/IQR tính từng user rồi macro. SMD là chênh lệch mean giữa eligible và other train-positive / pooled population SD; chỉ là mô tả effect size, không có giả định IID hoặc p-value.

| Chỉ số | All train-positive (5.396) | Eligible (492) | Other train-positive (4.904) | Warm val ineligible (31) |
|---|---:|---:|---:|---:|
| Train rating count mean | 148,27 | 246,90 | 138,37 | 327,13 |
| Train rating count median | 86 | 172,5 | 80 | 209 |
| Train rating count P25–P75 | 41–187,25 | 79–345 | 39–170,25 | 55,5–384 |
| Train positive count mean | 85,81 | 142,52 | 80,12 | 159,84 |
| Train positive count median | 54 | 102,5 | 50 | 129 |
| Train mean rating macro | 3,707 | 3,710 | 3,706 | 3,611 |
| Train positive fraction macro | 62,4% | 62,5% | 62,4% | 59,5% |
| Recency median (days) | 59,59 | 7,86 | 80,71 | 10,54 |
| Train history span median (days) | 0,035 | 6,917 | 0,031 | 6,535 |
| Validation event median (zeros included) | 0 | 13 | 0 | 2 |

Eligible vs other train-positive: SMD train-rating count +0,540, positive count +0,547, recency −1,190, mean rating +0,008, positive fraction +0,006. Cohort nghiêng về users có history dài/nhiều và recently active, không thấy khác biệt lớn về mean rating hoặc positive-rating fraction trong lịch sử. Warm val ineligible có nhiều train ratings nhưng validation chỉ 2 median events và không có positive, cho thấy điều kiện relevance cũng ảnh hưởng việc chọn cohort. Cold validation users có median 70 validation ratings (history train = 0), do đó loại cold users làm mất phần lớn event volume. Train-only users hoàn toàn không có val rating; không suy ra họ đã ngừng sử dụng dịch vụ.

| Train-positive activity band | Train users | Có val event | Eligible | Eligible/train band | Share eligible | Median relevant | Median candidates |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 4 | 0 | 0 | 0,00% | 0,00% | — | — |
| 1–20 | 955 | 47 | 46 | 4,82% | 9,35% | 23 | 3.646 |
| 21–50 | 1.624 | 82 | 72 | 4,43% | 14,63% | 6 | 3.609,5 |
| 51–100 | 1.297 | 126 | 123 | 9,48% | 25,00% | 6 | 3.546 |
| 101–300 | 1.325 | 208 | 194 | 14,64% | 39,43% | 8 | 3.374 |
| 301+ | 195 | 60 | 57 | 29,23% | 11,59% | 4 | 3.087 |

51,02% eligible users thuộc nhóm >100 train positives, so với 28,15% toàn train users. Chênh lệch eligibility theo activity rõ rệt (4,43–29,23% trong positive bands). Cần report các strata và paired user-level uncertainty khi model evaluation có kết quả; 46–72 users ở một số band là sample tương đối nhỏ. Không extrapolate macro NDCG của cohort sang toàn bộ users hay toàn bộ cold users. D02 chưa tính ranking metric hoặc CI thực nghiệm.

### Relevant items và full-ranking candidates

| Statistic (492 eligible) | Relevant distinct items/user | Candidate pool/user |
|---|---:|---:|
| Min | 1 | 2.222 |
| Mean | 25,71 | 3.415,10 |
| Median | 7 | 3.489,5 |
| P25 / P75 | 2 / 26 | 3.317 / 3.583 |
| P95 | 106 | 3.645 |
| Max | 658 | 3.658 |
| Tổng user-item entries | 12.648 | 1.680.231 |

Relevant items phủ 2.272 distinct movies; 284/226/150 eligible users có ít nhất 5/10/20 relevant items. Toàn bộ 492 có ≥20 candidates. Relevant/candidate entries = 0,753%. K=5/10/20 khả thi về mặt kích thước; cần tính IDCG với `min(K, relevant_count)` và cùng relevant set ở E01. Full ranking cần khoảng 1,68 triệu score entries (chưa đo inference runtime).

## 5. Sensitivity — development only

Giữ nguyên development horizon 900.189 rows và timestamp end `2000-12-29T23:43:34Z`; các cutoff được định trước bằng exact ranks `ceil(n_dev × nominal/90)` với nominal 60, 70, 75, 80, 85. Giữ cùng threshold ≥4, tie policy, all-rated train catalog và prior-seen rule. Không mở rộng/đánh giá trên test cho các phương án thay thế; 80 baseline tái lập chính xác. Số ngày validation là chênh lệch hai cutoff UTC.

| Nominal train/val (test horizon cố định) | Train rows | Val rows | Val days | Val users | Cold val users | Warm eligible | Eligible / train-positive | Relevant pairs | Median relevant |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 60/30 | 600.127 | 300.062 | 39,88 | 2.353 | 1.929 | 398 | 9,76% | 10.806 | 8 |
| 70/20 | 700.148 | 200.041 | 37,86 | 1.786 | 1.141 | 606 | 12,46% | 22.789 | 12 |
| 75/15 | 750.158 | 150.031 | 33,71 | 1.466 | 871 | 554 | 10,79% | 18.158 | 10 |
| **80/10 draft** | **800.168** | **100.021** | **27,37** | **1.134** | **611** | **492** | **9,12%** | **12.648** | **7** |
| 85/5 | 850.179 | 50.010 | 19,81 | 748 | 296 | 404 | 7,07% | 7.351 | 5 |

| Nominal | Eligible / all active val | Eligible / val events (event share) | SMD train rating count | SMD recency | Median candidates |
|---|---:|---:|---:|---:|---:|
| 60 | 16,91% | 6,89% | +0,451 | −1,366 | 3.431 |
| 70 | 33,93% | 21,52% | +0,383 | −1,299 | 3.500 |
| 75 | 37,79% | 22,93% | +0,476 | −1,188 | 3.498 |
| 80 | 43,39% | 23,74% | +0,540 | −1,190 | 3.489,5 |
| 85 | 54,01% | 27,19% | +0,554 | −1,192 | 3.490,5 |

Các cutoff không xóa selection bias. 70/20 thu được 606 eligible users (+114, +23,17%) và 22.789 relevant pairs (+80,18%) so với draft; giảm SMD activity nhưng recency bias vẫn mạnh, có nhiều cold users và giảm 100.020 train events. 75/15 là thỏa hiệp tăng 62 eligible users, giảm 50.010 train events. 85/5 tăng warm fraction trong active users do val ngắn, giảm số users/relevant pairs tổng cộng. Timestamps ở từng cutoff, tie sizes và activity-band counts có trong JSON.

**Primary recommendation:** giữ draft 80/10/10 nếu estimand nhóm thống nhất là quality cho warm returning users, vì nhiều dữ liệu train hơn 70/20 và 75/15, đủ candidates, chronology sạch. 70/20 là sensitivity đề xuất chỉ trên development, được chọn vì tăng số warm users và relevant pairs, giảm lệch activity, không vì test. Nếu nhóm ưu tiên độ bao phủ hoặc khả năng ổn định validation model selection thì có thể review 75/15 hoặc rolling chronological development folds, vẫn giữ nguyên test horizon và công bố protocol version trước mọi test benchmark. Kết quả model chưa tồn tại; không kết luận cutoff nào tối ưu theo NDCG. Không xem các test audit counts bên dưới như criterion chọn cutoff.

### Global vs per-user temporal (same development horizon)

| Chỉ số | Global draft | Per-user 8/9 development |
|---|---:|---:|
| Train / val events | 800.168 / 100.021 | 808.645 / 91.544 |
| Train users / val users | 5.400 / 1.134 | 6.011 / 5.659 |
| Cold validation users | 611 | 0 |
| Eligible users | 492 | 5.339 |
| Warm relevant pairs | 12.648 | 46.906 |
| Full candidate score entries | 1.680.231 | 18.749.154 |
| Val events strictly before latest global train event | 0 | 91.534 (99,99%) |
| Val events equal latest global train event | 0 | 0 |
| Val events sharing any train timestamp | 0 | 4.118 |

Global split giữ shared-time causality, cho phép nhận diện cold-start, nhưng nhỏ và lệch về returning/active users. Per-user split giữ chronological order cho từng user và có nhiều warm cases hơn, không có cold-user cases do cách chia. Khi các model hợp tác học shared static train, gần như mọi local validation event có một phần train của user khác ở thời gian tương lai. Timestamps bằng nhau cũng có thể xuất hiện hai phía khi xét toàn hệ thống. Local split phù hợp làm exploratory warm within-user sensitivity có nêu rõ giới hạn về global timeline; không dùng cho primary as-of evaluation. Giữ metrics/protocol khác nhau có nhãn riêng, không so trực tiếp như cùng cohort. [Ji et al. (2022)](https://arxiv.org/abs/2010.11060).

## 6. Fixed test feasibility — audit only

Chỉ xét cấu hình draft ban đầu 80/10/10. Candidate catalog và positive history dùng original train; prior-seen gồm cả train+val. Không tính model metrics, không dùng test để chọn threshold/cutoff/sensitivity/hyperparameter.

| Lý do (active test users) | Users | Events |
|---|---:|---:|
| Cold user so với train | 200 | 19.325 |
| Có train rating, không có train positive | 2 | 275 |
| Không có test positive | 16 | 42 |
| Có positives nhưng tất cả item cold | 1 | 1 |
| Có item trong catalog nhưng tất cả seen prior | 0 | 0 |
| Eligible | 990 | 80.377 |
| Total | 1.209 | 100.020 |

Universe ở audit này là train hoặc test (5.600 users, 4.391 train users không có test event); user chỉ ở val và không có train/test không thuộc mẫu số đó. New vs prior train+val = 29 users và 28 items; cold vs model train = 200 users và 33 items. Pair funnel 54.451 test positives → 43.524 có train-positive history → 43.482 trong train catalog → 43.482 relevant (0 previously seen). 990 eligible = 81,89% active test users. Relevant median 23, mean 43,92, min 1, max 588; candidate median 3.501, min 1.634, max 3.660, tổng 3.388.756 score entries; tất cả ≥20 candidates. Những con số chỉ chứng minh fixed draft có đủ warm cases/candidates để đo nếu được nhóm chấp thuận; không dùng để chọn primary design. Alternate cutoffs chưa được audit trên test.

## 7. Leakage audit và D03 gate

| Component | Code/evidence hiện có | Gate D03/E01 trước benchmark |
|---|---|---|
| Cutoff/partitions | `global_temporal_split` dùng timestamp ranks, exact ceil và ties. Test fixture disjointness, chronological order, float rounding. Development sensitivity chỉ nhận development dataframe. Fixed original test audit riêng. | Freeze cutoff + checksum partition, assert no crossing ties, no cross-partition overlap, version changes. |
| ID mapping | D02 loader giữ raw IDs; train user/item sets tính từ train. Test thay test-only IDs không ảnh hưởng train stats/alternative cutoffs. Mapping contiguous chưa triển khai. | Fit user/item maps chỉ từ train, unknown flags cho val/test, không build mapping từ full catalog; test future-only IDs. |
| Popularity | Full descriptive popularity chỉ phục vụ mô tả; method stats và head/tail đề xuất từ `development_summary(train, threshold)`. Independent verification counts train-only. | Fit popularity, head cutoff, novelty smoothing từ train, immutable train artifacts. |
| Features/content/graph/rules | Full metadata/genre chỉ mô tả. Development `genre_metadata` nhận train ratings và catalog lọc theo train IDs. Graph edges và FP basket từ train positives. Test mutation future labels, IDs và metadata ngoài train không ảnh hưởng development. | Fit transforms/profiles/graph/normalization/baskets từ train, không dùng future labels. Cold-item availability riêng. |
| BPR negative sampling | D02 chỉ dự toán pool từ train catalog và mọi train seen items, kiểm chứng độc lập. Không có negative sampler model đã thực thi. | Assert sampled negatives thuộc train catalog và không thuộc train seen; tuyệt đối không dùng val/test labels để loại negatives. |
| Candidates/relevant | Independent set implementation khớp D02 vectorized counters, exclusion gồm all prior rated items kể cả low rating; fixed test filter train+val. | Common candidate builder và eligible cohorts dùng cùng mọi model; val/test chỉ cung cấp labels cho evaluator, không fit model. |

## 8. Reproducibility và quality checks đã chạy

Đã thực thi từ repository root trong local Windows environment, Python 3.12.16. `uv.lock` hash `fe588188f4955ef3ede67cd43651027a537646854f409766b2366437361b2e9b`; protocol config hash `b7609dda6eff0ab8cd38fb0383640ddb025f75317a2f84951a8a444792a9cf8a`. Config không đổi. CI cập nhật để dùng lock, Linux job/chạy trên máy thành viên khác còn cần review.

```powershell
uv lock --check
uv sync --locked --check --group dev --extra eda
uv pip check
uv run --locked --extra eda ruff check .
uv run --locked --extra eda pytest
uv run --locked --extra eda python -m movie_rec.data.eda_cli
uv run --locked --extra eda python -m movie_rec.data.eda_readiness
uv run --locked --extra eda python -m nbconvert --to notebook --execute notebooks/ml1m_d02.ipynb --output ml1m_d02.executed.ipynb --output-dir artifacts/d02_final_review --ExecutePreprocessor.timeout=300
git diff --check
```

Thực tế pytest, Ruff, CLI, readiness và nbconvert được chạy trực tiếp qua `.venv/Scripts/` trong môi trường đã check lock (tương đương commands trên). Test suite 58/58 PASS (34 D01, 11 D02, 7 readiness, 1 integration, 5 ranking). Ruff PASS; `uv lock --check` resolved 65 packages, `uv sync --locked --check` 60 packages, không cần thay đổi; `uv pip check` compatible. Notebook 7/7 code cells PASS; CLI và notebook reproducible fields (ngoại trừ thời gian chạy/generation timestamp) khớp, 10 PNG đều valid và byte-identical, source/lock/config/figure hashes match. Readiness JSON có SHA-256 của EDA summary, source analysis và math audit; chạy lại riêng trong artifacts tạo JSON byte-identical với SHA-256 `2a9554daa2bda708a1a4cdca95f5d79dca62175f6ee8f1c92c5ea598fbf1a91b`. Git diff check PASS. Raw và local execution artifacts đều Git-ignored; fixture tạm do final review tạo đã được dọn. Source notebook không có output cells thực thi.

## 9. Quyết định cần human review trước D03

1. Primary estimand là warm returning users, report rõ cohort conditioning, cold/new/zero-positive và train-activity/recency strata. TV2 xác nhận macro user NDCG/Recall/Precision, coverage và paired user-level uncertainty có nhãn cohort.
2. Giữ 80/10/10 + ≥4 + all-rated train eligible catalog + full ranking K=5/10/20 theo draft, hoặc chọn alternative cutoff chỉ từ development evidence (phải version protocol). TV1/TV2 xác nhận cutoff, tie rule, candidate rule, no-refit primary và sensitivity 70/20; không tune test.
3. Phân biệt warm observed và zero-positive item/user, thống nhất fallback/log missing scores và separate cold-start protocol. TV3 review graph isolation/mapping và train-only negative sampling.
4. Review locked dev/EDA dependencies, PR evidence và backlog D03 tách khỏi D02. Không đổi quyết định agreed trong `docs/12_decisions.md`.

**AI/human verification:** AI hỗ trợ source review theo hai axes, đề xuất và áp dụng bản sửa, independent raw/mathematical and cohort audit, regression tests, rerun notebook. TV1/TV2/TV3 cần review logic, mẫu số, các effect sizes, cutoff options và scope trước khi chấp thuận. Độc lập chạy lại từ source/lock trên máy nhóm. Giới hạn: dữ liệu explicit ratings có self-selection, cohort không đại diện cho mọi user, không có slide gốc, chưa kiểm tra Linux và chưa có CI/model results thực tế. Không train, không sửa raw, không freeze protocol, chưa triển khai D03, chưa commit/push final review.
