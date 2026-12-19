# D02 — Exploratory Data Analysis & Data Understanding (MovieLens 1M)

**TV1 · E0 dataset audit · 19/12/2026 · Pending group review**

Final review và kiểm tra tính đại diện được ghi riêng tại [D02 Protocol Readiness](d02_protocol_readiness.md), cùng [JSON kiểm chứng](d02_protocol_readiness.json). Các bảng bên dưới đã được hiệu chỉnh sau regression test làm tròn cutoff. Protocol vẫn là draft.

## 1. Phạm vi, nguồn và cách tái lập

D01 đã được TV1 review và commit local `a24f0b2`. D02 chạy từ branch `feat/d02-exploratory-data-analysis` trên đúng archive có SHA-256 `a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20`. D01 validation được chạy lại trước khi đọc dữ liệu. [Manifest D01, license và nguồn chính thức](../docs/03_datasets.md). Harper và Konstan mô tả cách hệ thống MovieLens và tương tác người dùng hình thành các dataset. Rating tại thời điểm đánh giá là explicit feedback; timestamp không biểu thị thời điểm xem phim hoặc thời điểm phim thực sự được đưa lên hệ thống. [Harper & Konstan (2015)](https://doi.org/10.1145/2827872), [GroupLens README](https://files.grouplens.org/datasets/movielens/ml-1m-README.txt).

Slide gốc của môn học chưa có trong repository và chưa được cung cấp cho phiên làm việc. Chỉ sử dụng mapping khái niệm tại [docs/11_references.md](../docs/11_references.md) cùng các tài liệu khoa học có nguồn truy cập. Các khái niệm Data Understanding, data quality, statistics, sparsity, similarity, cohorting và support được áp dụng trực tiếp vào số liệu bên dưới. Chưa thực hiện clustering train profiles; cần xác nhận mục tiêu và biến đầu vào trước khi làm phần bổ trợ này.

```bash
uv sync --group dev --extra eda
uv run --extra eda python -m movie_rec.data.eda_cli
uv run --extra eda pytest
uv run --extra eda ruff check .
uv run --extra eda python -m nbconvert --to notebook --execute notebooks/ml1m_d02.ipynb --output ml1m_d02.executed.ipynb --output-dir artifacts/d02_notebook --ExecutePreprocessor.timeout=300
```

Trên máy OneDrive gặp lỗi hardlink khi cài dependency. Đã phục hồi bằng `uv sync --group dev --extra eda --link-mode copy`, sau đó dùng `uv sync --group dev --extra eda --link-mode copy --reinstall-package pyzmq` vì gói pyzmq cài dở. Python 3.12.16; NumPy 2.5.5, Pandas 3.1.2, Matplotlib 3.11.2, nbconvert 7.18.0, ipykernel 7.4.0. Dependency tối thiểu cho phân tích và execution notebook được khai báo ở extra `eda`; `uv.lock` ghi lại môi trường bootstrap + EDA để review. CI cài thêm extra này để chạy D02 unit tests. Các dependency model được chốt ở nhiệm vụ tương ứng.

- CLI gọi loader kiểm tra manifest từ D01, đọc ratings bằng ASCII, movies bằng Latin-1, chỉ lấy ID trong users.dat. Các cột rating/timestamp dùng integer và giữ raw IDs; chưa xuất schema chuẩn hóa D03.
- [JSON tổng hợp](d02_ml1m_summary.json) chứa counts, thống kê, validation, file hashes, timestamp và thời gian chạy. Lần chạy CLI ở final review mất 14,458 giây, gồm 8,362 giây xác minh D01 và đọc bảng. Tổng dung lượng các bảng đã load khoảng 32,61 MB theo `memory_usage(deep=True)`; peak RAM của toàn tiến trình chưa được đo. Không dựng dense user-item matrix. Các phép giao tập user cho ItemCF được thực hiện trên tập item mẫu. Provenance ghi fingerprint source code, config dataset/protocol, dependency lock và từng PNG.
- [Notebook](../notebooks/ml1m_d02.ipynb) gọi cùng package, diễn giải và hiển thị các biểu đồ. Bản notebook đã thực thi và kết quả kiểm tra tái lập lưu local dưới `artifacts/d02_notebook/` (ignored).
- `descriptive_full` chỉ mô tả toàn bộ dataset. `development_train` dùng phần train của draft global split, `development_comparison` chỉ dùng 90% dữ liệu development. `fixed_test_feasibility_audit_only` báo cáo khả thi của phương án 80/10/10 đã đề xuất trước EDA; test không được dùng để fit, tune hoặc chọn phương án. Không lưu partition chính thức, ID cá nhân, lịch sử rating hoặc demographics.

**Phương pháp thống kê:** density = số cặp quan sát duy nhất / (số user × số item); sparsity = 1 − density. Quantile dùng nội suy tuyến tính, standard deviation dùng population (ddof=0). Null là thống kê chưa xác định trên tập rỗng hoặc mẫu số bằng 0. Các số trong báo cáo được làm tròn từ JSON; tất cả số liệu là kết quả đo local, trừ nội dung được ghi rõ là dự toán hoặc đề xuất.

## 2. Dataset overview và data quality (full descriptive)

| Chỉ số | Local |
|---|---:|
| Rating records / unique user-item pairs | 1.000.209 / 1.000.209 |
| User catalog / có rating | 6.040 / 6.040 |
| Movie catalog / có rating | 3.883 / 3.706 |
| Catalog movie chưa có rating | 177 |
| Ma trận full catalog | 6.040 × 3.883 = 23.453.320 ô |
| Density / sparsity full catalog | 4,265% / 95,735% |
| Ma trận chỉ các movie có rating | 6.040 × 3.706 |
| Density / sparsity rated-only | 4,468% / 95,532% |
| Rating scale | 1–5, nguyên |
| Thời gian UTC | 25/04/2000 23:05:32 – 28/02/2003 17:49:50 |
| Dung lượng archive + 3 bảng + README | 30.822.933 bytes (~29,39 MiB) |

D01 không phát hiện missing field, schema/type sai, duplicate record/key/pair, foreign key sai, rating ngoài miền hay timestamp invalid. `movies.dat` có 50 dòng non-ASCII không giải mã được bằng UTF-8, đọc được bằng Latin-1. 0 movie thiếu year dạng `(YYYY)` cuối title, 0 rating có năm timestamp nhỏ hơn năm ghi trong title. Đây là kiểm tra cấu trúc, chưa xác minh năm hoặc title với nguồn khác. User tối thiểu 20 ratings là điều kiện chọn mẫu của dataset, nên kết quả không đại diện cho người dùng mới thực sự ngoài MovieLens. [GroupLens README](https://files.grouplens.org/datasets/movielens/ml-1m-README.txt).

## 3. Rating, user activity và rating bias (full descriptive)

Rating mean = **3,5816**, median = 4, std = 1,1171; P25–P75 = 3–4; P05–P95 = 1–5.

| Stars | Rating count | Tỷ lệ |
|---:|---:|---:|
| 1 | 56.174 | 5,62% |
| 2 | 107.557 | 10,75% |
| 3 | 261.197 | 26,11% |
| 4 | 348.971 | 34,89% |
| 5 | 226.310 | 22,63% |

![Rating distribution and mean distributions](figures/d02_ml1m/01_rating_distribution.png)

| Statistic | Ratings/user (all users) | Ratings/movie (all catalog) |
|---|---:|---:|
| Min | 20 | 0 |
| Mean | 165,60 | 257,59 |
| Median | 96 | 109 |
| P25 / P75 | 44 / 208 | 26 / 330 |
| P90 / P95 | 400 / 556 | 706,6 / 1.032,8 |
| P99 | 906,66 | 1.756,76 |
| Max | 2.314 | 3.428 |
| Upper IQR fence (Q3 + 1,5×IQR) | 454 | 786 |
| Above upper fence | 475 users | 325 movies |

Activity groups (descriptive, số ratings/user): 1–20: 86 users; 21–50: 1.707; 51–100: 1.338; 101–300: 1.954; 301+: 955. Nhóm 301+ chiếm khoảng 15,81% users và tạo 50,18% ratings. Đây là long-tail activity thực tế, giữ các quan sát cực trị vì chúng có thể phản ánh sở thích/hoạt động thật. Macro mean của user mean ratings = 3,7027, std = 0,4296, P05–P95 = 2,952–4,346. Chênh lệch trung bình so với global mean (bias proxy) có median +0,154, P05 = −0,629, P95 = +0,765. Macro mean rated-movie mean = 3,2389, std = 0,6728. JSON chứa phân phối tỷ lệ mỗi mức rating qua users và movies (quantiles theo entity); mean của phim rất ít đánh giá có độ bất định lớn. Chênh lệch macro/micro và raw bias proxy chưa tách được ảnh hưởng của item mix/exposure; nếu làm adjusted cosine hoặc bias correction cần fit train-only và review riêng.

![User activity and movie popularity](figures/d02_ml1m/02_activity_popularity.png)

## 4. Movie popularity, concentration và content metadata (full descriptive)

Gini được tính trên vector counts đã sắp tăng $x_{(i)}$ bằng $G=2\sum i x_{(i)}/(n\sum x)-(n+1)/n$. Gini full catalog = **0,6503**, rated items only = 0,6336. Nói lên sự tập trung interactions trong dữ liệu đầu vào. Tính top p% với `ceil(p × số catalog items)`; thứ hạng của các phim có cùng counts cần tie-break deterministic khi tạo cohort D03.

| Top popular catalog | Số movie | Tỷ lệ ratings |
|---:|---:|---:|
| 1% | 39 | 9,09% |
| 5% | 195 | 29,32% |
| 10% | 389 | 45,75% |
| 20% | 777 | 66,68% |

329 phim chỉ có 1–5 ratings, 473 phim có 1–10 ratings (bao gồm 329 phim trên), 177 phim chưa có rating. Phần 80% catalog còn lại nhận 33,32% ratings. Pearson giữa popularity và average rating = +0,358, Spearman = +0,346 (3.706 rated movies); đây là association và có thể chịu selection bias, không kết luận độ phổ biến gây ra rating cao. Quan sát concentration tạo động lực kiểm tra coverage, novelty và long-tail performance khi đánh giá. Nghiên cứu về popularity bias cũng khảo sát rủi ro gợi ý tập trung vào head items. [Abdollahpouri et al. (2019)](https://arxiv.org/abs/1901.07555).

![Long tail and cumulative popularity](figures/d02_ml1m/03_long_tail_cumulative.png)

[Popularity vs mean rating — aggregate hexbin](figures/d02_ml1m/07_popularity_vs_average_rating.png).

MovieLens 1M có 18 genre, 301 chuỗi tổ hợp genre khác nhau. Cả 3.883 movies có genre hợp lệ và year dạng cuối title; năm min 1919, median 1994, max 2000. Drama (1.603 phim), Comedy (1.200), Action (503) là các nhóm catalog lớn. Genre multi-label làm tổng counts theo genre vượt số phim; heatmap $M^\top M$ trên ma trận nhị phân movie-genre 3.883×18 đo số phim chung hai nhãn. Genre diversity trung bình = 15,54 genre/user, median 16/18, entropy trung bình 3,271 bits; macro assignment share Drama 17,96%, Comedy 16,94%, Action 11,73%. Các con số không phải phân phối exclusive lựa chọn phim. Mỗi rating đóng góp một lượt cho từng genre của phim; entropy tính $-\sum_g p_g\log_2 p_g$ từ phân phối assignments của mỗi user. Nhãn rộng tạo profiles tương đối nông, người dùng có thể xem/lựa chọn nhiều thể loại. Tỷ lệ rating ≥4 của Film-Noir = 76,35% và Documentary = 72,26%, nhưng khác biệt exposure và sample size cần được cân nhắc. Không suy ra causal preferences. Metadata có thể hỗ trợ gợi ý theo nội dung dựa trên thuộc tính item và user profile. [Lops et al.](https://doi.org/10.1007/978-0-387-85820-3_3).

![Genre counts and genre co-occurrence](figures/d02_ml1m/04_genres.png)

Trung bình 1,65 genres/phim. Cặp genre thường đồng xuất hiện nhất là Comedy–Drama (226 phim), Drama–Romance và Comedy–Romance (204 phim mỗi cặp).

[Movie release year](figures/d02_ml1m/06_release_year.png).

## 5. Temporal structure (full descriptive)

Monthly counts/active users/active items/mean stars được tính theo UTC. Tháng 11/2000 có nhiều rating nhất (290.793, 2.357 active users, 3.552 active movies), gần 29,07% toàn bộ rating. Tháng đầu 04/2000 có 11.396 ratings, mean 3,553; tháng cuối 02/2003 có 1.496 ratings, mean 3,456. Đây là các tháng quan sát gồm phần tháng không đầy đủ ở đầu khoảng, không suy ra mức tăng/giảm từ hai điểm này. Số lượng hoạt động biến thiên mạnh nên split theo tỷ lệ events không tương ứng với tỷ lệ thời gian. JSON có monthly fraction rating ≥4 để khảo sát hành vi theo thời gian.

Có 242.527 timestamp groups bị tie (784.281 events nằm trong groups có ít nhất 2 events), group lớn nhất = 30. Có 244.982 nhóm `(user, timestamp)` bị ties. Giữ ties cùng một partition; tránh diễn giải thứ tự rating ở cùng giây. [Ji et al., temporal leakage](https://arxiv.org/abs/2010.11060).

![Interactions over time](figures/d02_ml1m/05_interactions_over_time.png)

Sparsity sample gồm 240 users và 240 catalog movies chọn đều không hoàn lại bằng seed 42, quan sát 2.276 interactions. Chia các trục thành nhóm 20; heatmap chỉ hiển thị density của block 20×20, không hiển thị user IDs hoặc lịch sử cá nhân. Mẫu minh họa, không thay thế tỷ lệ density tính chính xác trên toàn bộ dataset.

![Sparsity sample block densities](figures/d02_ml1m/09_sparsity_blocks.png)

## 6. Threshold sensitivity và implications (development train)

Khảo sát descriptive full và draft train với mẫu số cố định trong mỗi scope. Full catalog = 6.040 × 3.883 (gồm cả 177 phim chưa được rating); draft train global = 5.400 × 3.662 với 800.168 ratings, item catalog gồm mọi item có train rating. User/item coverage là tỷ lệ có ít nhất một positive trong catalog của scope đó.

| Scope | Threshold | Positive pairs | % ratings | Density | User coverage (count) | Item coverage (count) |
|---|---:|---:|---:|---:|---:|---:|
| Full descriptive | 3+ | 836.478 | 83,63% | 3,567% | 6.039 | 3.628 |
| Full descriptive | 4+ | 575.281 | 57,52% | 2,453% | 6.038 | 3.533 |
| Full descriptive | 5+ | 226.310 | 22,63% | 0,965% | 6.014 | 3.232 |
| Train development | 3+ | 670.211 | 83,76% | 3,389% | 5.399 | 3.570 |
| Train development | 4+ | 463.021 | 57,87% | 2,341% | 5.396 | 3.469 |
| Train development | 5+ | 184.780 | 23,09% | 0,934% | 5.359 | 3.164 |

**Proposed:** giữ rating ≥4 làm phương án chính để review, vì ở train nó giữ 57,87% interactions, 99,93% observed users và 94,73% observed items. 3+ tăng density nhưng bao gồm rating trung tính có thể yếu về ý nghĩa positive; 5+ chọn feedback mạnh hơn nhưng giảm positive density từ 2,341% xuống 0,934% và chỉ còn 86,40% item coverage. Ngưỡng 4+ có 4 train users và 193 train items không có positive. Đề xuất dựa trên semantics và train data, chưa có kết quả validation model. Nếu nhóm muốn so sánh ngưỡng, định nghĩa rõ variant và đánh giá validation trên cùng protocol trước freeze; không so sánh trực tiếp metrics có relevant definitions khác nhau.

![Positive threshold sensitivity](figures/d02_ml1m/08_positive_thresholds.png)

### Ảnh hưởng đến bảy phương pháp (tất cả số liệu train ở 4+)

| Phương pháp | Bằng chứng định lượng | Đề xuất thiết kế (pending review) |
|---|---|---|
| Most Popular | Positive popularity Gini 0,7158; top 1/5/10/20% train catalog chiếm 12,70/36,79/54,29/74,49% positive pairs; top 20% có ngưỡng count 184. All-rated train Gini 0,6375. | Count train positives làm baseline. Đo head/tail coverage và novelty bên cạnh NDCG. Định nghĩa head là top 20% theo train positive count (tie-break raw item ID), tail là phần còn lại; báo cáo riêng zero-positive items. [Popularity bias](https://arxiv.org/abs/1901.07555). |
| ItemCF | Mẫu 256/3.662 train items, seed 42, 32.640 unordered pairs. Median co-rating 5 users, 18,52% cặp không overlap; median co-positive 1, 45,48% cặp không overlap; 25,16% cặp có ≥5 co-positive users. | Similarity trên sparse positive columns, log zero norms/low overlap. Giữ draft neighbor/shrinkage grid để pilot trên validation; exact overlap tính bằng giao tập ID trong mẫu, không suy ra chính xác toàn bộ item pairs. [Sarwar et al. (2001)](https://grouplens.org/site-content/uploads/Item-Based-WWW-2001.pdf). |
| Content | Cả 3.662 train items có genre; toàn catalog có 18 genre với 301 chuỗi tổ hợp. Không có synopsis/tags trong release 1M. | Multi-hot genre và user profile từ positives train. Xác nhận cutoff metadata availability nếu đánh giá cold item. Title/year là feature bổ sung phải review; genre hạn chế khả năng phân biệt phim có cùng nhãn. [Lops et al.](https://doi.org/10.1007/978-0-387-85820-3_3). |
| FP-Growth | 5.396 nonempty baskets / 5.400 train users; 7 singleton baskets, mean 85,74, median 54, P95 262, max 1.209. Support 1/2/5% tương ứng ít nhất 54/108/270 users, còn 1.554/1.088/501 frequent singletons. Tổng C(basket,2) = 43.308.530 và C(basket,3) = 4.732.020.636 lượt occurrence; giới hạn trên cho số pattern riêng có thể xuất hiện trước khi lọc support. | Dùng transaction là unique liked items/user, support denominator tất cả train users như draft. Pilot `min_support` và `max_len=2/3`, log rule coverage, runtime/memory, giao thức fallback. FP-tree nén và khai thác pattern hiệu quả hơn candidate generation, nhưng số patterns vẫn có thể rất lớn. [Han et al. (2004), mở rộng công trình 2000](https://hanj.cs.illinois.edu/pdf/dami04_fptree.pdf). |
| BPR-MF | 463.021 positive pairs, 5.396 positive users. Số item train chưa được đánh giá/user có median 3.576, min 1.813, 0 users hết negative pool. | Sample từ catalog train loại tất cả item đã rating train; chưa đánh giá chỉ là unobserved, không coi là negative thật. Không dùng val/test để loại negative. BPR dùng pairwise ranking objective trên implicit feedback. [Rendle et al. (2009)](https://proceedings.mlr.press/r7/rendle09a.html). |
| EASE | Item-item shape 3.662²; 1 ma trận float32 51,16 MiB, float64 102,31 MiB; 3 ma trận float64 khoảng 306,94 MiB. Mẫu co-positive cho Gram off-diagonal nonzero density khoảng 54,52%; chỉ của mẫu 256 items. | Dense item relation có chi phí lưu trữ O(I²), dense solve thường O(I³). Pilot CPU, dùng sparse input và đo peak RAM/thời gian của solver; dự toán bộ nhớ không gồm temporaries hoặc overhead. Công trình mô tả linear closed-form model. [Steck (2019)](https://arxiv.org/pdf/1905.03375). |
| LightGCN | 5.400 user nodes + 3.662 item nodes, 463.021 positive edges, 926.042 entries nếu undirected symmetric adjacency, bipartite density 2,341%. 4 isolated user nodes, 193 isolated item nodes; median user/item degree 54/35, P95 262/552,95. | Sparse adjacency, degree normalization và isolate policy; có thể giữ catalog chung và fallback/coverage reporting riêng cho zero-positive nodes. Graph chỉ chứa positive train edges. [He et al. (2020)](https://arxiv.org/pdf/2002.02126). |

ItemCF support sample và chi phí EASE/FP-Growth là khảo sát dữ liệu/dự toán, chưa đo runtime của model. FP-Growth basket mean và quantiles gồm toàn bộ 5.400 train users (4 empty baskets); support dùng mẫu số 5.400. `singleton_support` trong JSON có thêm số users có ít nhất một frequent singleton: 5.396 (100%) ở support 1%, 5.395 (99,98%) ở cả 2% và 5%, mẫu số coverage là 5.396 positive users. Đây là upper bound cho khả năng nối luật (rule coverage chưa đo). Head boundary có 3 items cùng positive count 184. Train positive-user cohort sizes theo các bins `0 / 1–20 / 21–50 / 51–100 / 101–300 / 301+` lần lượt là 4 / 955 / 1.624 / 1.297 / 1.325 / 195. Giữ sáu phương pháp + Most Popular theo phạm vi đã chốt, chưa có kết luận phương pháp tốt nhất.

## 7. Cold-start & temporal feasibility (development proposal)

Đọc `configs/protocols/warm_topk_v1.json` ở trạng thái proposed. Dùng Global Temporal Split thử nghiệm với cumulative ranks ceil(0,8N) và ceil(0,9N), gán toàn bộ timestamp group tại cutoff vào phía trước. Chỉ giữ partitions trong RAM để audit. Cutoff thử nghiệm:

| Cutoff | UTC | Tied rows tại giây cutoff | Rows mục tiêu / thực tế tích lũy |
|---|---|---:|---:|
| 80% | 02/12/2000 14:52:18 | 4 | 800.168 / 800.168 |
| 90% | 29/12/2000 23:43:34 | 1 | 900.189 / 900.189 |

Train = 800.168 ratings, 5.400 users, 3.662 items; validation = 100.021 ratings. So sánh **chỉ trên 900.189 event development** với per-user temporal split, tỷ lệ train mục tiêu 8/9 cho mỗi user; giữ ties của từng user cùng phía trước cutoff. Cả hai dùng đúng threshold draft 4 và cùng định nghĩa relevance. Chênh lệch counts thực tế đến từ per-user rounding/ties.

| Development | Global | Per-user |
|---|---:|---:|
| Train rows | 800.168 | 808.645 |
| Train users / items | 5.400 / 3.662 | 6.011 / 3.658 |
| Val rows | 100.021 | 91.544 |
| Val users / items | 1.134 / 3.305 | 5.659 / 3.348 |
| Val new/cold users vs train | 611 (53,88%) | 0 (0%) |
| Val new/cold items vs train | 16 (0,48%) | 20 (0,60%) |
| Val events trước latest global train timestamp | 0 | 91.534 |
| Val events trùng bất kỳ train timestamp | 0 | 4.118 |
| Warm eligible val users | 492 (43,39%) | 5.339 (94,35%) |
| Warm relevant pairs | 12.648 | 46.906 |
| Median candidates / eligible user | 3.489,5 | 3.568 |
| Tổng score entries nếu full ranking | 1.680.231 | 18.749.154 |

Warm eligible: ít nhất 1 positive train và ít nhất 1 positive partition thuộc catalog item có bất kỳ train rating, đồng thời chưa được user đánh giá trong prior history (gồm rating thấp). Candidate count = kích thước train catalog − số unique prior rated items thuộc train catalog. Tất cả warm eligible users đều có ít nhất 20 candidates ở hai thiết kế. Khả năng full ranking khả thi về số lượng candidate, cần benchmark thời gian thật ở E01/M01.

Per-user có nhiều warm cases hơn nhưng có 91.534/91.544 val events xảy ra trước sự kiện train muộn nhất toàn hệ thống và 4.118 events trùng timestamp với ít nhất một train event. Điều này cho phép mô hình hợp tác tiếp cận thông tin từ future của một user khác nếu dùng shared static train. Global split tránh quan hệ thời gian nghịch này. [Ji et al. (2022)](https://arxiv.org/abs/2010.11060). **Proposed:** tiếp tục Global Temporal Split draft cho primary warm returning-user evaluation. Final review đã khảo sát các cutoff 60/70/75/80/85 trong cùng development horizon và đo selection bias của cohort; xem [kết quả và đề xuất sensitivity](d02_protocol_readiness.md). Các counts mới của per-user dùng ceil chính xác bằng phân số 8/9; 139 events trước đây biến thành train do số thực đã được chuyển về validation. Dữ liệu full, global split, tất cả thống kê train và fixed test audit giữ nguyên.

### Fixed global test feasibility audit (không dùng thiết kế)

Phần sau chỉ đo tính khả thi của phương án 80/10/10 đã cấu hình trước. Không thử các cutoff/threshold khác trên test và không dùng các counts sau để chọn thiết kế.

| Audit | Kết quả |
|---|---:|
| Test events | 100.020 |
| Distinct users/items | 1.209 / 3.407 |
| New users/item so với train+val | 29 (2,40%) / 28 (0,82%) |
| Cold users/item so với train | 200 (16,54%) / 33 (0,97%) |
| Warm eligible users với relevant items (seen train+val excluded) | 990 |
| Warm relevant pairs | 43.482 |
| Median candidate count; total score entries | 3.501; 3.388.756 |
| Eligible users có ≥20 candidates | 990 |

![Cold-start and temporal feasibility](figures/d02_ml1m/10_temporal_feasibility.png)

New user/item nghĩa là xuất hiện rating lần đầu sau cutoff đối với dữ liệu đã quan sát. Cold vs model train có thể gồm user/item đã xuất hiện trong validation mà model chưa fit. Low-interaction/low-popularity là có lịch sử train nhưng ít, khác với cold. Zero-positive có train ratings nhưng không đạt threshold; cần phân biệt với new user/item. Đề xuất primary warm ranking dùng cùng eligible set cho các model, lưu số lượng từng exclusion; cold-start riêng (pop fallback cho cold user nếu có candidate; content metadata cho cold item nếu xác minh metadata availability). Đây là proposed policy, chưa thống nhất fallback hoặc protocol cold-item.

## 8. D03 — Khuyến nghị preprocessing và evaluation (proposed/pending review)

1. Giữ raw bất biến và checksum D01. Parser dùng delimiter `::`, Latin-1 movies, int64 raw IDs/timestamp, rating finite/range 1–5; genre multi-hot 18 labels. Chuẩn hóa item ID theo schema dự án, zip-code/demographics không đưa vào features. Year parse từ title cần kiểm tra giá trị trước khi dùng.
2. Không có missing/duplicate invalid cần sửa ở release hiện tại. Nếu parser gặp lỗi trong tương lai, reject/quarantine có counts và review; duplicate user-item policy dự thảo earliest event phải được nhóm xác nhận (không dùng future để thay đổi train). Giữ valid activity outliers. Phân nhóm activity bằng train-positive count với bins đề xuất `0`, `1–20`, `21–50`, `51–100`, `101–300`, `301+` và report cohort sizes; có thể điều chỉnh bins trên development nếu quá thưa.
3. Xác nhận rating ≥4, global temporal draft 80/10/10, ties cùng partition, cutoff/partition fingerprints. Fit mapping contiguous indices chỉ trên train, lưu raw ID mapping và unknown flags in val/test; không merge ML1M/ML20M.
4. Catalog chính = mọi item có train rating. Mọi model dùng train positives theo threshold chung (content profile từ train only), không đưa future interactions vào graph, association baskets, sample negatives hoặc popularity bins. Test exclude all seen train+val. Fit transforms ở train; validation dùng để tune theo ngân sách đề xuất, test giữ đến khi freeze. Cùng K=5/10/20, NDCG@10 primary, Recall/Precision, eligible coverage, novelty, raw fallback/unknown/exclusion rates; giữ draft metric formula. Không thay đổi config/evaluation contract trong D02. Reproducible comparisons đòi hỏi thống nhất evaluation và tuning conditions. [Anelli et al. (2022)](https://arxiv.org/abs/2203.01155).
5. Cặp candidate/user được tính từ partition trước cutoff; kiểm thử ties, no-seen, unknown user/item, disjointness, leakage và deterministic mapping trên fixture D03. Bàn giao TV2 SplitBundle + candidate semantics/eligibility/counts; TV3 train-only index maps, zero-degree policy và graph fixture. Tạm thời roadmap cũ gộp split contract vào D02, task D02 hiện tại chỉ yêu cầu EDA và feasibility; cần nhóm cập nhật backlog D03 khi review.

**Giới hạn:** dữ liệu cũ (2000–2003) và chọn mẫu users tối thiểu 20 ratings; ratings phản ánh explicit feedback chịu self-selection và exposure lịch sử, không đo thời lượng xem/CTR. Metadata title/year/genre không có lịch sử availability chi tiết. Genre assignments và correlation chỉ là mô tả; sample overlap có uncertainty và chưa đo toàn bộ pairs. Các dự toán EASE và FP-Growth chưa đo RAM/runtime của model. Chưa có slide gốc, chưa kiểm chứng Linux và chưa khóa official split. Chưa huấn luyện model, chưa tải MovieLens 20M.

## 9. Kiểm chứng và human–AI collaboration

- D01 preflight revalidation, 38/38 tests và Ruff đạt; commit D01 local sau xác nhận của TV1.
- D02 unit tests synthetic kiểm tra count/density, rating statistics, Gini, threshold, ties, candidate exclusion kể cả rating thấp, cold entities, development isolation, co-occurrence, sparse sample, empty inputs và D01 manifest bị thiếu. Final review bổ sung regression tests cho provenance, cutoff, distinct pairs, cohort exclusions và synthetic integration. **58/58 tests PASS** (34 D01, 11 D02, 7 readiness, 1 integration, 5 ranking); Ruff PASS; `git diff --check` PASS.
- Đối chiếu từng parsed rating/movie/user ID với raw bằng Python và kiểm chứng độc lập 3.876 scalar values (gồm Gini, các mẫu số, quantiles, method statistics, time, candidate sets). Notebook final review chạy từ đầu tới cuối bằng nbconvert, 7/7 code cells thành công trong 12,765 giây EDA; aggregate fields tái lập chính xác và cả 10 PNG trùng SHA-256 với CLI. Source notebook output-free; file executed nằm trong `artifacts/d02_final_review/` và bản tái lập ở `artifacts/d02_notebook/` (Git-ignored). Đã kiểm tra hình ảnh ở D02 và tính toàn vẹn PNG ở final review.
- AI hỗ trợ lựa chọn phép thống kê, viết code/fixtures, nguồn paper, chạy EDA, tạo figures và diễn giải. TV1 cần độc lập kiểm tra bằng fixture tay density, Gini, overlap, cutoff, prior-filter; đối chiếu checksum và thống kê từ JSON với notebook. TV2 review protocol/candidate và cold cohorts, TV3 review memory, index map và graph. Chưa có group approval với các proposal; cần xác nhận trước D03.

### Checklist nghiệm thu

- [x] D01 verified, branch tạo từ commit D01 đã được TV1 chấp thuận.
- [x] Dataset overview, quality, rating/user/movie/temporal/popularity/genre statistics từ dữ liệu thật.
- [x] Development-only threshold và method-specific analysis; test feasibility audit riêng theo draft.
- [x] 10 PNG research figures bao phủ 12 yêu cầu biểu đồ, gồm sample sparsity.
- [x] CLI reusable, aggregate JSON, notebook trình bày và reference paper.
- [x] Tests, lint, independent aggregate cross-check, notebook execution và tái lập 10 figures.
- [ ] TV1/TV2/TV3 review math, evidence và proposed D03 decisions, PM phê duyệt trước commit D02/PR.
