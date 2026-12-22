# M02-A · Thiết kế Item-based Collaborative Filtering

**Sử dụng hiện hành.** Xem [S02 đã được TV1 chấp thuận](#s02--đơn-giản-hóa-checkpoint) cho save/load checkpoint trực tiếp và tương thích v2/format 1, [E01](e01.md) cho validation và [Roadmap](../08_roles_and_roadmap.md#current-implementation-status) cho trạng thái adapter. Dùng lại prepared bundle tương thích theo [D04](../15_shared_data_contract.md). Các giai đoạn M02-A–E bên dưới ghi lại thiết kế, kiểm chứng và handover tại thời điểm thực hiện. Chỉ tái lập các phép đo lịch sử khi cần theo [quality gates](../13_quality.md).

**Ready for Design Review** · TV1 · 20/12/2026 · base `5bcd4097798a51e056aa7850c209a7dd919eea44` (merge PR #2). Đề xuất cho M02-B là cosine trên positive train, giảm trọng số cặp ít bằng chứng, giữ tối đa L cạnh đi ra từ mỗi phim nguồn và cộng các phiếu từ lịch sử thích của user. So sánh với M01 trên cùng cohort để đo giá trị cá nhân hóa (RQ1), theo dõi coverage, novelty và chi phí (RQ4). Chưa fit recommender, tune hoặc đo ranking metrics.

## Cơ sở học thuật và phạm vi áp dụng

| Nguồn đã đọc | Nội dung dùng cho thiết kế | Giới hạn chuyển giao |
|---|---|---|
| Sarwar, Karypis, Konstan & Riedl (2001), *Item-Based Collaborative Filtering Recommendation Algorithms* | So sánh các cột phim, hiệu chỉnh theo trung bình của người chấm, tương quan giữa phim và dùng tổng rating có trọng số trong neighborhood | Bài toán ước lượng rating dùng cả độ lớn rating. Trong binary Top-N, mỗi lịch sử thích có giá trị 1; chuẩn hóa như công thức rating prediction có thể xóa tín hiệu nhiều hàng xóm cùng ủng hộ. [DOI](https://doi.org/10.1145/371920.372071) · [correlation](https://ra.ethz.ch/cdstore/www10/papers/519/node13.html) · [adjusted cosine](https://ra.ethz.ch/cdstore/www10/papers/519/node14.html) · [weighted sum](https://ra.ethz.ch/cdstore/www10/papers/519/node16.html) |
| Anelli et al. (2022), *Top-N Recommendation Algorithms* | Bảng 2 và phần so sánh ML-1M, Amazon, Epinions: kết quả UserKNN/ItemKNN phụ thuộc giao thức, khác biệt cả về coverage. MostPop là đối chứng cho ảnh hưởng tần suất. | Không dùng thứ hạng hoặc cấu hình paper để chọn winner cho global temporal split. [DOI](https://doi.org/10.1145/3503252.3531292) · [toàn văn](https://arxiv.org/pdf/2203.01155) |
| Koren (2010), *Factor in the Neighbors*, §2.2 | Thu nhỏ correlation khi ít người cùng chấm bằng hệ số dựa trên support. | Áp dụng nguyên lý lên cosine và **co-positive** count là lựa chọn của dự án. Support khác số co-raters của explicit model. [DOI](https://doi.org/10.1145/1644873.1644874) · [§2.2](https://courses.ischool.berkeley.edu/i290-dm/s11/SECURE/a1-koren.pdf#page=5) |
| Hu, Koren & Volinsky (2008), *Collaborative Filtering for Implicit Feedback Datasets*, §4 | Tách biểu diễn preference nhị phân và độ tin cậy của quan sát; thiếu hành vi positive có nhiều nguyên nhân. | Đây là công trình factorization. ML-1M có rating explicit; threshold của D04 tạo tín hiệu binary cho ranking, không có nhật ký xem. [DOI](https://doi.org/10.1109/ICDM.2008.22) · [§4](https://www.chrisvolinsky.com/publications/17546.pdf) |
| RecBole v1.2.0, ItemKNN | `ComputeSimilarity` chuẩn hóa dot với tích norms cộng shrink và epsilon, chọn top neighbors; predict dùng tích interaction matrix với W. | Shrink cộng ở mẫu khác hệ số theo co-count dưới đây, giá trị grid không quy đổi trực tiếp. [Source](https://raw.githubusercontent.com/RUCAIBox/RecBole/v1.2.0/recbole/model/general_recommender/itemknn.py) |
| Elliot, ItemKNN, bản master đọc ngày review | `Similarity.initialize` chọn matrix implicit hoặc ratings, giữ top theo **cột**, nhân URM với W để tạo predictions. | M02 đề xuất giới hạn theo **hàng nguồn** để giới hạn chi phí online. Tránh materialize mọi user score và không dùng pickle. [Source](https://raw.githubusercontent.com/sisinflab/elliot/master/elliot/recommender/knn/item_knn/item_knn_similarity.py) |

**Slide môn học.** Đã đọc các tệp local trong Downloads. *Recommender Systems* slides 4–6 phân biệt ranking với dự đoán giá trị; 51–54 minh họa item neighborhood trên ratings, 55–58 tách dựng similarity offline và suy luận online. *Distance and Similarity* slides 11, 15–16 bàn về hướng vector và ảnh hưởng của chiều lớn; slide 26 dùng giao/hợp cho Jaccard. *Data Understanding* (trang PDF 13–14, 55) phân biệt thuộc tính binary/ordinal và sử dụng quantile mô tả phân bố. *Lect 4 Data Preprocessing and Preparation* (trang PDF 13–14, 40–41, 47) bàn về missing values, discretization và binarization. Ở đây observed mask phân biệt rating thấp với chưa rating; threshold 4 do protocol quy định. Chỉ dẫn tài liệu môn học ở [course mapping](../11_references.md).

## Phương án similarity và aggregation

Với user u, phim i, X_ui = 1 khi rating train >=4, các ô còn lại bằng 0. G = XᵀX, p_i = G_ii và c = G_ij là số user cùng thích. O_i là tập user có rating bất kỳ cho i, T = O_i ∩ O_j. Ký hiệu cos_T(a,b) = Σ_T ab / √(Σ_T a² Σ_T b²). Mọi biến đổi, means, norms đều lấy từ train.

| Phương án | Công thức và giả định | Trade-off trên dữ liệu sparse và chi phí |
|---|---|---|
| Co-occurrence | c. Mỗi user đóng một phiếu cho mỗi cặp thích. | Dễ diễn giải; head items và user hoạt động mạnh đóng góp nhiều. Tích sparse integer, chỉ giữ c>0. Baseline cho similarity. |
| Binary cosine | c/√(p_i p_j). Norm tính trên **toàn bộ** user train. | Giảm lợi thế head so với raw c. Hai phim mỗi phim một positive từ cùng user vẫn đạt 1. Zero norm bỏ cạnh; chỉ cần G và p. Phù hợp primary. |
| Jaccard | c/(p_i+p_j−c). Xem hai phim như hai tập người thích. | Bỏ qua đồng vắng mặt, phạt union lớn; dễ chấm 1 cho singleton trùng nhau. Cùng chi phí per edge với cosine; union 0 bỏ cạnh. Đối chứng ý tưởng, ngoài grid. |
| Explicit cosine | Σ_T r_ui r_uj / (√Σ_{O_i}r_ui² √Σ_{O_j}r_uj²), zero-fill cho phép tính dot; variant overlap-only dùng cos_T. | Dùng độ lớn rating nhưng rating 1–5 đều dương, hai phim cùng bị chấm thấp vẫn giống nhau. Overlap-only với một co-rater luôn đạt 1. Dùng sparse rating matrix và observed mask; số observed lớn hơn số positive. |
| Adjusted cosine | cos_T(r_ui−μ_u,r_uj−μ_u), μ_u là mean các rating quan sát của u. | Khử khác biệt thang điểm mỗi user; giữ cả residual âm. Mean của sparse user kém ổn định, norm có thể bằng 0. Cần tổng bình phương trên overlap từng cặp và mask để giữ observed residual bằng 0. Hợp explicit rating hơn primary. |
| Pearson | corr_T = cos_T(r_ui−mean_T(r_i),r_uj−mean_T(r_j)); convention khác dùng mean item trên toàn bộ O_i. | Đo đồng biến, không nhạy offset item. Pairwise Pearson cần ≥2 co-raters và cả hai phương sai dương; với 2 quan sát có thể ra ±1. Nhiều accumulator theo cặp (n, sums, squares, cross-product). Trên co-positive binary, hai cột đều constant 1 nên không xác định. |
| Minimum support / significance | Loại c<m hoặc nhân min(1,c/m), m>0. | Một so sánh/phép nhân mỗi edge. Hard cutoff có thể làm biến mất mọi cạnh của tail item. Soft cap bão hòa sau m, nhạy quanh ngưỡng. |
| Shrinkage | w = cosine × c/(c+λ), c>0, λ≥0. | Một phép scale/edge. Giữ bằng chứng yếu nhưng giảm hạng tương đối; cũng có thể ưu tiên head. λ=0 khôi phục cosine. |
| Pruning | Giữ L trọng số lớn nhất mỗi nguồn sau shrinkage; tie theo raw target ID tăng. | Giới hạn bộ nhớ và latency, có thể mất edge duy nhất tới target ít phổ biến. W trở thành có hướng dù similarity ban đầu đối xứng. |

Với d_u là số phim positive của u, tích co-count cần công việc tỷ lệ Σ d_u² (cộng thêm quản lý sparse indices). Các explicit variants dùng số phim **observed** mỗi user thay d_u; mỗi moment/mask thêm một hệ số chi phí. Cả hai có thể cần O(I²) bộ nhớ nếu giữ toàn bộ cặp. Nếu tính trực tiếp một cặp bằng giao hai posting list đã sort, thời gian O(|O_i|+|O_j|); overlap nhỏ tiết kiệm dữ liệu nhưng làm ước lượng tương quan thiếu ổn định.

Với explicit weighted prediction, một dạng là Σ_j s_ij r_uj / Σ_j |s_ij| trên các neighbors u đã rate, phải xử lý mẫu bằng 0; centered variant cần cộng lại baseline phù hợp. Với positive binary và trọng số dương, chia tổng phiếu cho tổng trọng số **các cạnh đã match** sẽ cho 1 ở mọi target có support. Chia theo số phim thích của cùng user chỉ nhân một hằng số trong ranking. Đề xuất giữ tổng thô để một phim được nhiều lịch sử thích liên quan ủng hộ có thể vượt phim chỉ nhận một phiếu.

## Audit train-only trên MovieLens 1M

D02 mô tả Gini số lượt rating trên full catalog 0,6503 và activity lệch về một nhóm user. Đây là bối cảnh EDA lịch sử; các số dưới đây tính lại **chỉ trên train** của `warm_topk_v1`, fingerprint `9c660c3df74e284309999cbcfe3627bf32d7b472a9b612f28bd433a4cc190c3f`. [D02](../../reports/d02_ml1m.md) · [protocol](../06_evaluation.md)

5.400 users × 3.662 items, 463.021 positive pairs, 4 users và 193 items có norm 0. Mật độ X 2,3415%. Sau bỏ diagonal, 3.459.336 / 6.703.291 cặp **không thứ tự** có c>0 (51,61%; sparsity 48,39%). Không cần tính similarity weights hoặc tạo model để đo đại lượng này.

| Phân bố | Kết quả |
|---|---|
| c trên cặp có overlap, min / Q1 / median / Q3 / P90 / P99 / max | 1 / 1 / 3 / 10 / 30 / 141 / 1.605 |
| Cặp có 1 positive chung; cặp có 1–5 positive chung | 950.881; 2.133.266 |
| Số neighbors mỗi item trước prune, min / P10 / Q1 / median / Q3 / P90 / max | 0 / 280,5 / 1.232,25 / 2.101 / 2.697 / 2.976,9 / 3.334 |
| Items có degree 0 / <5 / <20 / <50 / <100 | 193 / 193 / 201 / 231 / 259 trên 3.662 (5,27% / 5,27% / 5,49% / 6,31% / 7,07%) |
| Pearson giữa p_i và degree trên toàn catalog | 0,5683; association mô tả, có cả zero-positive items |

Co-count nhỏ xuất hiện thường xuyên. Với c=1, hệ số shrink ở λ=10 và 50 là 1/11 và 1/51; với c=50 là 5/6 và 1/2. Shrink có thể giảm singleton tình cờ trùng nhau, nhưng tail item thực sự liên quan cũng chịu phạt. Dữ liệu train giải thích **vì sao cần thử** shrinkage; chưa cho biết λ nào cải thiện NDCG.

Tái lập audit trong môi trường pipeline của repo (quantile tuyến tính, degree tính cả isolates):

```python
from pathlib import Path
import numpy as np
from movie_rec.data.prepared_io import load_train_bundle

train = load_train_bundle(Path("data/processed/ml1m/warm_topk_v1"))
X = train.positive.astype(np.int32)
G = (X.T @ X).tocsr()
p = G.diagonal()
G.setdiag(0)
G.eliminate_zeros()
degree = np.diff(G.indptr)
print(X.shape, X.nnz, (np.diff(X.indptr) == 0).sum(), (p == 0).sum())
print(G.nnz // 2, np.quantile(G.data, [0, .25, .5, .75, .9, .99, 1]))
print([(G.data <= m).sum() // 2 for m in [1, 5, 10, 50]])
print(np.quantile(degree, [0, .1, .25, .5, .75, .9, 1]))
print([(degree < m).sum() for m in [1, 5, 20, 50, 100]])
print(np.corrcoef(p, degree)[0, 1])
```

**Bộ nhớ lý thuyết, chưa đo peak RSS.** Một array dense I² float32/int32 tốn 51,16 MiB, float64 102,31 MiB. CSR đầy đủ 6.918.672 cạnh có hướng dùng 52,80 MiB (data và indices 4 bytes, indptr 4 bytes). Chi phí CSR có thể vượt dense ở mật độ này. Sau cắt L=20/50/100, trần CSR lần lượt 0,573/1,411/2,808 MiB, kể cả indptr. Các số trên không bao gồm X, temporaries, Python hoặc allocator. Dùng block B hàng nguồn trên CPU để giới hạn workspace O(BI); không lưu song song full Gram và full similarity.

## Thuật toán đề nghị cho M02-B

W[i,j] là phiếu từ **phim nguồn i** đến **phim đích j**. Mỗi hàng i có tối đa L đích. Cắt theo cột sẽ giới hạn số nguồn của một đích nhưng không giới hạn số phiếu phải duyệt từ mỗi phim thích. Không symmetrize sau prune. Với H_u là các phim user thích trong train, điểm ứng viên j là Σ_{i∈H_u} W[i,j]. Chỉ trả key khi có ít nhất một cạnh retained có trọng số dương. Với công thức này, không có trường hợp có bằng chứng mà tổng bằng 0; xuất 0 khi thiếu cạnh sẽ che mất fallback của D04.

```text
fit(train):
    verify metadata, axes, binary CSR and config
    X = positive CSR cast to int32 before multiplication
    p = train positive item counts
    for source block Q:
        C = transpose(X[:, Q]) @ X
        for i in Q:
            for stored (j,c) in row i where j != i, c>0 and p_i,p_j>0:
                a = c / (sqrt(float64(p_i)) * sqrt(float64(p_j)))
                weight = a * c / (c + lambda)
            select first L by (-weight, raw_target_id)
            store selected positive weights as float32, columns in index order
    retain W in CSR, mappings and positive train histories

score(raw_user, raw_candidates):
    validate integer IDs; encode with train mapping
    unknown user or empty positive history -> {}
    for liked i in canonical ascending history:
        accumulate W[i,j] in float64 for requested known targets j
    return finite scores keyed by supported raw candidate IDs
```

Never index -1. Duplicate candidates collapse to one key. Unknown items, zero-norm items, pruned/unreachable targets are unsupported. Declare `ModelCapabilities(False)`. Positive history comes from TrainBundle only. Validation eligibility, all-prior exclusions (including low ratings), score ties and supported-first fallback belong to D04. The wrapper can reject an ineligible user before calling score. Remaining slots are filled by train popularity then ascending raw ID, including zero-count candidates. [Contract §§3–6](../15_shared_data_contract.md)

**Complexity.** X storage O(P+U); optionally keep CSC for extracting source columns cheaply. Co-products across blocks cost roughly O(Σ d_u²), plus sparse traversal and block setup. For degree n_i, deterministic full sort costs O(Σ n_i log n_i); a bounded heap is an optional optimization with O(Σ n_i log L), preserving the secondary key at the boundary. W storage O(IL). Score with candidate lookup set costs expected O(C + |H_u|L) time, O(C) extra memory. Distinguish neighbor limit L from recommendation length K.

## Golden example (tính tay, đã kiểm bằng NumPy)

Raw IDs A=10, B=20, C=30, D=40, E=50. E chỉ có low rating bởi user khác u2; vẫn thuộc train catalog. Các ô dưới là positive indicator. u2 chỉ từng rate A,C nên candidates của u2 là B,D,E.

```text
       A B C D E             A B C D E
u1     1 1 0 0 0       A     3 2 1 1 0
u2     1 0 1 0 0       B     2 3 1 1 0
u3     0 1 1 0 0       C     1 1 2 0 0
u4     1 1 0 1 0       D     1 1 0 1 0
                        E     0 0 0 0 0
       X                     XᵀX
```

Toy L=2, λ=1. Các cặp có overlap là AB (cos=2/3, shrink 2/3, w=4/9), AC và BC (1/√6, 1/2, w≈0,204124), AD và BD (1/√3, 1/2, w≈0,288675). CD không có overlap. Bỏ self; E không có neighbor. Sau prune:

| Nguồn | Đích theo thứ tự chọn |
|---|---|
| A | B, D |
| B | A, D |
| C | A, B (tie) |
| D | A, B (tie) |
| E | rỗng |

u2 nhận B = W[A,B]+W[C,B] = 0,64856859, D = W[A,D] = 0,28867513. E thiếu key. Top-2 là B,D; nếu K=5, wrapper nối E bằng fallback và trả (20,40,50), ngắn hơn K. Kết quả phân biệt W với Wᵀ vì C→B được giữ còn B→C bị cắt. Với L=1, cả C và D chọn A do raw ID nhỏ hơn; kiểm tie ở ranh giới prune. Golden là kỳ vọng cho unit tests, không phải kết quả benchmark.

**Dtype regression.** Với 300 users cùng thích hai phim, uint8 matmul cho c=44 do 300 modulo 256; cast int32 **trước** matmul cho đúng 300 (đã chạy). Trên ML-1M, c lớn nhất 1.605; cast sau matmul đã mất thông tin. Float32 biểu diễn chính xác các count nguyên của train này nhưng làm tròn cosine; dùng float64 cho norm, shrink và selection, chỉ cast khi lưu. Trên toy, sai lệch lớn nhất khi chuyển W sang float32 là 7,43×10⁻⁹. Chấp nhận sai số score với atol=1e-6 ở toy, kiểm đúng raw IDs và thứ tự; score rất gần nhau trên dữ liệu lớn có thể đổi thứ tự vì lượng tử hóa. Tie inference dựa trên score thực trả.

## Experimental design và implementation plan

- **Grid cần TV1 duyệt.** L ∈ {20,50,100} × λ ∈ {0,10,50} = 9 configurations, một lần mỗi cấu hình deterministic. Giữ cả hai: L điều khiển coverage/cost, λ thay đổi thứ tự ngay trước prune. λ=0 là ablation. Cố định c_min=1; thêm ngưỡng nữa vừa trùng mục đích regularization vừa tăng ngân sách. Config hiện tại chỉ có neighbors=50. M02-B mới bổ sung shrinkage sau duyệt.
- **Sau nghiệm thu E01.** Fit từng cấu hình trên primary train; dùng chung warm validation, full-ranking, K=5/10/20. Chọn bằng macro NDCG@10; đề xuất khi bằng nhau ở precision đầy đủ ưu tiên L nhỏ rồi λ nhỏ. Ghi coverage trước/sau fallback, unsupported, user fallback rate, novelty, head/tail và activity cùng latency. Freeze trước test; không refit bằng validation trong primary. Chưa có best configuration.
- **Adapter.** Dự kiến `ItemCF(neighbors, shrinkage)` trong stub hiện có; `fit(train)->None`, `score(user_id,candidate_ids)->Mapping[int,float]`, `save(directory)`, classmethod `load(directory,train)`. Kiểm L nguyên dương, λ hữu hạn không âm, reject bool; không giữ labels hay loader/path evaluation. Dùng lịch sử và mapping từ bundle tương thích cả khi restore.
- **Artifact version 1 đề xuất.** Thư mục mới chứa `model_metadata.json` tạo bằng ModelArtifactMetadata, W dạng NPZ gồm data float32, indices/indptr int32, shape=(I,I), JSON manifest ghi format version, orientation source-row, params, dtype và SHA-256 của NPZ. Không pickle. Ghi staging, chỉ công bố thư mục hoàn tất, từ chối overwrite. Load kiểm model_id/version, shared schema, train split, processed và hai mapping fingerprints trước khi đọc W. Kiểm digest, shape/dtypes, monotonic pointers kết thúc đúng nnz, cột hợp lệ sorted unique, row degree ≤L, finite 0<w≤1, không diagonal/cạnh zero-positive. Metadata lỗi, checksum lệch, thiếu file phải báo lỗi.
- **Tests dự kiến.** Toy xác minh đầy đủ Gram/norm/shrink, transpose, tie top-L, score cộng, λ=0, L vượt degree, zero norms, uint8 overflow, sparse vs dense float64 oracle. Thử unfitted, invalid/raw IDs không liên tục, unknown users/items, known zero-history, duplicate/empty candidates, target có positive nhưng không có cạnh tới. Test shared wrapper trên low-rated seen, tie score và fallback. Roundtrip tái lập scores/rank, mismatch mapping cùng kích thước, state hỏng và fit/save/load khi chỉ có train. CPU integration trên train + validation smoke sau duyệt; evaluator do TV2 phụ trách.
- **Measurement.** Ghi code/config/hash, versions, CPU/threads và block size. Đo wall time bằng perf_counter riêng cho load, cast/Gram, prune, serialize và total fit; lấy peak process RSS khi fit (gồm native sparse buffers), bytes của W và checkpoint. Đo median/p95 score-only và full wrapper trên cùng danh sách warm users, báo số candidates, K, số vòng warmup/repeats. So với M01 cùng máy và cùng input. Ước tính bộ nhớ phía trên chưa phải measured RSS.

## Quyết định cần review

Bằng chứng từ train xác nhận overlap nhiều nhưng thường yếu, full CSR chưa tiết kiệm bộ nhớ, zero-positive entities tồn tại và uint8 không đủ cho co-count. Cơ sở toán học và toy xác nhận hướng W, tie rule và score cộng. Tăng NDCG hoặc giảm popularity bias vẫn là giả thuyết; exposure, heavy users, threshold làm mất mức độ rating, pruning và warm cohort đều giới hạn diễn giải. Thiết kế chỉ được lập ngân sách cho ML-1M; mở rộng 20M cần profiling riêng.

TV1 cần chốt source-row pruning, sum không chuẩn hóa, omit khi thiếu evidence, grid/tie rule và schema/dtype trước M02-B. AI thực hiện tổng hợp nguồn, audit train-only và đối chiếu toy; human verification còn pending. Tệp này là deliverable thiết kế duy nhất của M02-A; implementation, benchmark và tuning thuộc các bước sau.

## M02-B · Core implementation và train-only smoke

**Ready for M02-C, chờ TV1 review.** Phạm vi implementation theo yêu cầu M02-B, trên branch
`feat/m02-itemcf`, base main `5bcd4097798a51e056aa7850c209a7dd919eea44`.
Preflight xác nhận M02-A có phương án toán, nguồn, golden example, sizing và kế hoạch kiểm thử.
Giữ các thay đổi local đã có trong `itemcf.py` và config. Grid nghiên cứu vẫn cần nghiệm thu
ở giai đoạn validation.

### Thiết kế thực thi

`ItemCF` v1 nhận `neighborhood_size=50`, `shrinkage=10`, `block_size=256` từ
`configs/models/itemcf.json`. Tên tham số neighborhood_size được giữ theo bản M02-A local;
block_size là tham số thực thi và được ghi tường minh để tái lập. L=50, λ=10 là pilot defaults
theo evidence overlap trong M02-A, chưa có bằng chứng lựa chọn tối ưu theo NDCG.

Từ positive CSR X, mỗi block nguồn Q tính C = X[:,Q]ᵀX bằng int32. Với pᵢ là positive
count, c = Cᵢⱼ > 0 và i ≠ j, trọng số là

$$
w_{ij} = \frac{c}{\sqrt{p_i p_j}} \frac{c}{c+\lambda}.
$$

Chọn tối đa L đích theo trọng số float64 giảm dần, raw item ID tăng dần khi bằng điểm, lưu
trọng số float32 trong CSR canonical. Matrix W sau prune có hướng theo phim nguồn. Với mỗi
phim j do caller cung cấp, score là tổng Wᵢⱼ từ các phim i user thích ở train. Chỉ xuất raw ID có
bằng chứng dương. Unknown user, unknown item, zero-positive item và target thiếu cạnh được omit.
Nguyên lý item neighborhood từ Sarwar et al. (2001), shrinkage support từ Koren (2010),
với lựa chọn binary co-positive và source-row pruning của dự án, như các nguồn ở M02-A.

Fit giữ mapping và bản sao positive history, không nhận EvaluationBundle. D04 cung cấp candidate
filtering, xếp hạng và popularity fallback. Load xác minh sidecar về model/version, contract và
bundle fingerprints trước khi đọc state, kiểm SHA-256 của NPZ và metadata, fingerprint của
parameters.json và fingerprint trực tiếp của hai raw-ID axes cùng positive history đã fit.
Kiểm dtype, shape, pointers, canonical indices, finite 0<w≤1, zero-positive, diagonal và row degree.
Checkpoint gồm similarity.npz, model_metadata.json và parameters.json, không pickle. Save staging
vào thư mục tạm, sau đó copy bằng exclusive create vào thư mục mới hoặc rỗng của caller; parameters.json
được xuất cuối. Save dở dang bị từ chối khi load, cần dùng thư mục checkpoint mới khi retry.
Load khôi phục W và history từ train tương thích mà không fit lại.

Chi phí tích sparse xấp xỉ O(Σᵤdᵤ²), cộng traversal và overhead block. Full sort mỗi hàng
có nᵢ đích khác self tốn O(Σᵢnᵢ log nᵢ). Bộ nhớ model O(P+U+I+IL), workspace fit
O(P+BI+IL) với B là block size, P là số positive pairs. Encode C candidates bằng sorted
mapping mất O(C log I), sau đó tra lookup và cộng phiếu O(C+|Hᵤ|L); extra memory O(C).
Không materialize toàn bộ user-item scores.

### Smoke ngày 20/12/2026

Windows CPU, Intel64 Family 6 Model 186 Stepping 2, 12 logical CPUs, Python 3.12.16,
NumPy 2.5.5, SciPy 1.18.1, uv 0.13.13. Chạy bằng source local của branch, với
`PYTHONPATH=src`, source SHA-256
`ec75e602ae95ecdb917e97ab5849e03222ca70d5fc6b9612c838470eaf0b8f62`, lock SHA-256
`c547d70b824dfd0174392407f3bc7a512f887720a3de39b89c5cf4b2eb19e98d`.
Mỗi lần chạy dùng một process riêng, cùng L=50/λ=10; chỉ thay block size để kiểm tra workspace
và tính bất biến của ma trận. GPU không tham gia.

Input local đã copy riêng manifest.json và train/ sang thư mục tạm, không có evaluation/.
Load train thành công và kiểm checksum. Processed fingerprint
`515f4540dd4f562784b410c8423befa2b8d0a2565d3a4790b35db1795a30cf9c`.
Train split fingerprint
`9c660c3df74e284309999cbcfe3627bf32d7b472a9b612f28bd433a4cc190c3f`
(định danh train đã nêu trong M02-A). Shape 5.400 × 3.662, 463.021 positives,
193 phim zero-positive, khớp evidence thiết kế.

| B | Trần payload block CSR int32 (MiB, bỏ indptr) | Fit (s) | Peak RSS sau load (MiB) | Peak RSS sau fit (MiB) |
|---:|---:|---:|---:|---:|
| 128 | 3,58 | 1,330 | 144,54 | 144,54 |
| 256 | 7,15 | 1,519 | 144,51 | 144,51 |
| 512 | 14,30 | 1,347 | 144,90 | 147,80 |

RSS lấy từ Windows GetProcessMemoryInfo, giá trị peak lũy kế của cả process gồm load bundle,
native sparse buffers và Python. Peak sau fit bằng peak sau load ở hai cấu hình đầu không
đồng nghĩa fit không cấp thêm RAM. Mỗi cấu hình chỉ đo một lần nên chưa kết luận B nào nhanh nhất.
B nhỏ giới hạn Gram workspace nhưng tăng số block/traversal; L ảnh hưởng state và số cạnh
có thể duyệt khi score. Trần state lý thuyết L=20/50/100 ở M02-A lần lượt 0,573/1,411/2,808 MiB.
Ở L=50, ba B tạo đúng cùng CSR fingerprint
`93f80ba1e4e6b184c45fd10d447747bc0851a4d8c45b3840e28ca035ba7da35b`,
172.559 edges, 1.395.124 bytes (1,330 MiB) so với 52,80 MiB full CSR lý thuyết.
Checkpoint 825.513 bytes (0,787 MiB) cho cả ba lần. B=256 giữ nguyên default.

Với B=256, load train 0,303 s, save 0,130 s, restore 0,019 s. Smoke score các candidate
chưa được rating train của 32 user đầu tiên có positive history (theo internal index).
113.210 candidate pairs, 13.016 được hỗ trợ, median score-only 4,28 ms và P95 5,70 ms/user.
Kiểm đúng toàn bộ CSR buffers và score maps trước/sau load. Các số trên là kiểm tra kỹ thuật
train-only; không dùng relevance, validation/test, chọn cấu hình hoặc báo ranking metrics.

Ví dụ tái lập shape, state và roundtrip bằng bản sao chỉ chứa manifest, train/ trong một Python process
từ repo root, với `train_only_path` và `new_checkpoint_path` là hai đường dẫn local do reviewer chọn.

```python
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from movie_rec.data.prepared_io import load_train_bundle, array_fingerprint
from movie_rec.models.itemcf import ItemCF

path = Path(train_only_path)
assert not (path / "evaluation").exists()
train = load_train_bundle(path)
params = json.loads(Path("configs/models/itemcf.json").read_text(encoding="utf8"))["params"]
model = ItemCF(**params)
t = perf_counter()
model.fit(train)
print("fit_seconds", perf_counter() - t)
w = model.similarity
print(w.shape, w.nnz, w.data.nbytes + w.indices.nbytes + w.indptr.nbytes)
print(array_fingerprint({"data": w.data, "indices": w.indices, "indptr": w.indptr}))
model.save(Path(new_checkpoint_path))
restored = ItemCF.load(Path(new_checkpoint_path), train)
for u in np.flatnonzero(np.diff(train.positive.indptr))[:32]:
    raw_u = int(train.mapping.users.decode(int(u)))
    candidates = train.mapping.items.decode(train.negative_pool(int(u))).tolist()
    assert restored.score(raw_u, candidates) == model.score(raw_u, candidates)
```

### Review checklist

- `uv sync --locked --group dev --extra eda --extra pipeline --offline --link-mode copy`
  thành công; locked sync check không cần thay đổi môi trường. Full pytest 136 passed (11,29 s,
  trong đó 31 case ItemCF), Ruff check và git diff --check đạt. Pytest dùng basetemp và cache_dir
  ở TEMP để tránh cache OneDrive bị từ chối ghi.
- Files M02-B gồm adapter, model config, unit tests ItemCF và method note này.
- Toy golden kiểm weights, shrink, directed top-L, ties và score cộng. Dense oracle kiểm nhiều
  L/λ/B trên toy; thêm regression co-count 300, raw-ID boundary, zero norm, unsupported,
  D04 wrapper với low rating, isolation khi sửa synthetic held-out labels, checkpoint roundtrip,
  fingerprint mismatch, corrupted CSR và thư mục checkpoint do caller tạo sẵn.
- Tương thích D04 `fit/score/save/load/capabilities`. Khi E01 được nghiệm thu, TV2 có thể dùng
  registry adapter v1 và đọc sidecar qua save; M02-B không cần import PR #3.
- Giới hạn: binary threshold bỏ độ lớn rating, pruning làm mất bằng chứng, activity/overlap thiên lệch,
  float32 có thể tạo tie ở inference. Chưa kiểm tài nguyên ML-20M, chưa tuning hoặc đo NDCG/Novelty,
  chưa Content-based. Checkpoint hash kiểm toàn vẹn local; không xác thực đối với người có thể sửa
  đồng thời state và tất cả hash.
- AI hỗ trợ review thiết kế, hoàn thiện implementation local, viết/chạy tests và smoke resource.
  Human verification công thức, toy, evidence và nghiệm thu M02-B còn pending.

## M02-C · Independent correctness & integration testing

**Ready for M02-D, chờ TV1 review** · 20/12/2026. Branch local `feat/m02-itemcf`,
HEAD/main/origin/main và GitHub main cùng SHA `5bcd4097798a51e056aa7850c209a7dd919eea44`.
Preflight giữ các file M02-A/B chưa commit. GitHub PR #3 vẫn open, draft, mergeable,
head `00a111753fcc7bad1695620bb15a900841dcb661`. Ba merge blocker E01 từ audit TV1
vẫn nằm ngoài phạm vi M02-C. Kiểm tra dựa trên D03/D04 và M01 đã merge, không import E01.

### Findings

| Severity | Finding, reproduction và xử lý |
|---|---|
| Medium — đã sửa | **M02-C1: Tie đúng về toán học bị tách bởi roundoff float64 tại Top-L.** Toy có nguồn raw 100 với p=3, đích raw 10 có p=9, c=3, đích raw 20 có p=1, c=1. λ=0, L=1. Hai trọng số bằng 1/√3 nhưng phép tính trực tiếp cho 0,5773502691896257 và 0,5773502691896258. Bản M02-B giữ raw 20, trái tie-break raw ID tăng. Test `test_mathematical_tie_at_pruning_boundary` fail trước bản sửa và pass sau bản sửa. [Reference test](../../tests/unit/test_itemcf_reference.py). |
| Low — giới hạn định dạng | λ hữu hạn cực lớn, ví dụ 1e100, có thể tạo trọng số không biểu diễn được bằng float32 dương. Fit từ chối bằng ContractError, giữ semantics omit cho candidate thực sự thiếu evidence. Regression `test_unrepresentable_positive_weights_fail_fit`. Grid M02-A không gặp trường hợp này. |

Không phát hiện lỗi mức Critical/High hoặc lỗi D03/D04/M01 mới trong phạm vi test này.
M02-C1 sửa tại `ItemCF._build_similarity` trong [itemcf.py](../../src/movie_rec/models/itemcf.py).
Vẫn sort float64 trước khi lưu. Khi hai cạnh ở hai phía ngưỡng L nằm trong cửa sổ
8 epsilon float64 tương đối, so sánh toàn bộ nhóm sát ngưỡng bằng rational squared weight.
Với λ=a/b là giá trị binary float chính xác và cùng nguồn i, thứ tự wᵢⱼ dương tương đương
thứ tự c⁴/[pⱼ(bc+a)²], vì b²/pᵢ là hằng số dương. Dùng số nguyên/Fraction để so sánh,
sau đó raw target ID tăng khi bằng nhau. Cửa sổ số học chỉ xác định các cạnh cần so lại;
giá trị rational quyết định thứ tự kể cả khi hai trọng số gần nhau nhưng khác nhau thật.
Regression `test_exact_order_for_nearly_equal_shrunk_weights` kiểm λ=2 và số float liền
sau 2, với winner thay đổi đúng theo công thức. Các cạnh còn lại dùng đường vectorized
hiện có. Không đổi công thức cosine, shrinkage, định dạng CSR hoặc candidate policy.

Model version tăng từ pilot v1 lên **2** để checkpoint đã fit trước bản sửa không được dùng
nhầm. Artifact format_version vẫn là 1. Smoke xác nhận v1 thực tế của M02-B bị từ chối
trước khi đọc state, v2 load thành công. TV2 khi đăng ký vào E01 cần lấy model_version
từ ItemCF hiện tại.

### Independent reference

`tests/unit/test_itemcf_reference.py` tự tạo likes/observed bằng NumPy trước khi gọi
D03 builder, dùng raw IDs không liên tục. Dense oracle tính Gram int64 bằng XᵀX, norm
từ diagonal, cosine và shrinkage bằng dense broadcast, loại diagonal, chọn neighbor
bằng exact squared-weight rational trên tất cả cạnh. Score tính bằng dense vector × W,
không gọi similarity/scoring helper của production. So membership Top-L, canonical CSR,
neighbor order theo stored weights, score key/value và final ranking. Golden M02-A
đối chiếu được cả Gram, neighbor list và hai điểm cộng. Các case degenerate riêng
gồm (1,1) all-zero, (1,1) positive, (1,4) equal similarity, (300,2) co-count vượt uint8.
D03 từ chối train partition không có rating; all-zero positive history trên train
catalog hợp lệ vẫn fit/save/load được.

So sánh randomized trên 12 seeds cố định `7, 19, 42, 123, 256, 512, 2026, 31415,
65537, 8675309, 271828, 987654`. Mỗi seed thử bốn bộ (L, λ, B):
`(1, 0, 1)`, `(3, 1, 3)`, `(5, 0.5, 4)` và `(100, 10, 100)`.
Các shapes quan sát từ 4 đến 20 users và 8 đến 20 items, có low-rated cells,
zero-positive user/item và raw IDs không liên tục. Tổng 48 fits và 1.256 score-map/rank-list
comparisons trên full mixed candidate input (kể cả unknown/duplicate) và unseen subset.
Các cấu hình chỉ dùng để kiểm correctness trên toy, không phải tuning.

| Seed | Shape | Max absolute weight error | Max absolute score error | Rank lists |
|---:|---|---:|---:|---:|
| 7 | 20×16 | 2,97277e−8 | 2,04583e−7 | 160 |
| 19 | 14×12 | 2,93704e−8 | 1,75114e−7 | 112 |
| 42 | 5×19 | 2,97138e−8 | 9,91285e−8 | 40 |
| 123 | 4×17 | 2,97138e−8 | 1,42980e−7 | 32 |
| 256 | 11×18 | 2,60815e−8 | 7,20312e−8 | 88 |
| 512 | 9×8 | 2,89023e−8 | 7,03288e−8 | 72 |
| 2026 | 18×8 | 2,93293e−8 | 3,92005e−8 | 144 |
| 31415 | 12×14 | 2,97984e−8 | 1,10855e−7 | 96 |
| 65537 | 10×9 | 2,60815e−8 | 4,36602e−8 | 80 |
| 8675309 | 16×12 | 2,97650e−8 | 8,42929e−8 | 128 |
| 271828 | 20×19 | 2,97277e−8 | 1,22884e−7 | 160 |
| 987654 | 18×20 | 2,88992e−8 | 3,71992e−7 | 144 |

Max toàn bộ 12 randomized cases so với reference float64 là 2,9798356893095956e−8
cho similarity, 3,7199247593378004e−7 cho điểm cộng. Dùng relative tolerance 6e−8
cho trọng số và score dương so với float64, phù hợp unit roundoff float32 khoảng
5,96e−8; positive sums giữ cùng bound tương đối vì không có cancellation. So score
với oracle sau lượng tử hóa W sang float32 cho max absolute difference đúng 0 trong
48 fits, với assertion rel=1e−14, abs=1e−15 để dung sai phép cộng float64. Các key và
rank lists đều khớp chính xác với reference sau lượng tử hóa; không dùng tolerance
để bỏ qua membership sai.

Spy trong `test_sparse_fit_limits_product_blocks` trên 17×23, B=5 xác nhận năm
sparse products có output 5×23 (4 lần) và 3×23 (1 lần). CSR/CSC toarray/todense
bị chặn trong fit, W có tối đa 23×4 edges. Đối chiếu source không thấy allocation
dense I×I. B≥I cho phép một Gram sparse block theo tham số; đây là trade-off workspace
đã ghi ở M02-A/B.

### Integration D04

Existing train-only isolation test thay synthetic validation/test labels và giữ W/score
giống nhau. M02-C thêm fixture hai partition trên raw catalog [11,23,37,51,81].
Hai eligible users 101 và 205, loại user cold 999 và zero-positive 517. Validation
candidates lần lượt [23,37,81] và [11,37,51,81]; phim 51 bị user 101 rating thấp
trong train nên không được score bởi wrapper. L=1, λ=0, model hỗ trợ riêng phim 23
và phim 11. Shared D04 recommend_with_fallback tại K=3 trả (23,37,81) và (11,37,51).
Phim 81 zero-positive được nối bởi fallback khi cần, không xuất artificial zero
ở score map. Các diagnostic được đối chiếu bằng mẫu số tính tay:

| Diagnostic | Kết quả |
|---|---:|
| Eligible users / evaluated | 2 / 2 |
| Candidate score coverage | 2/7 |
| Unsupported candidates | 5 |
| Fallback recommendations | 4 |
| User fallback rate | 2/2 |
| Catalog coverage trước fallback | 2/5 |
| Catalog coverage sau fallback | 5/5 |

Synthetic test partition có prior gồm cả validation low rating và positive.
Candidate list của 101 còn (23,), của 205 còn (11,37,81). Kiểm K lớn hơn số
candidate trả danh sách ngắn và không đưa seen item trở lại. D04/M01 source
và config protocol không thay đổi; regression tests của các thành phần này đều pass.

### Checkpoint robustness

Existing roundtrip đối chiếu CSR, score maps, wrapper results; spy chặn fit trong load.
Test save vào thư mục đã tạo rỗng và từ chối overwrite, metadata/version/split/mapping
mismatch, actual axes và positive history mismatch. M02-C mở rộng corruption fixtures
gồm thiếu sidecar/NPZ, NPZ truncate hoặc dư array, stale parameters fingerprint, format,
orientation, contract/model ID, input fingerprint và parameter dư. Structural checks
dùng NPZ đã cập nhật checksum để thật sự đi qua integrity layer: NaN, Inf, 0, âm,
trọng số >1, shape, diagonal, zero-positive target, pointer endpoint/nonmonotonic,
index âm/vượt catalog, duplicate, unsorted, index dtype và row vượt L đều bị từ chối.
Không tái tính similarity khi load. Integrity ở đây dựa trên sidecar và checksum local,
không xác thực người có quyền thay cả state và mọi hash.

### Regression, coverage và train-only smoke

Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1. Coverage.py 7.18.0 được cài offline
vào TEMP, chạy bằng PYTHONPATH cùng src, không đổi pyproject hay uv.lock.
`coverage run --branch --source=movie_rec.models.itemcf -m pytest` với basetemp/cache
ở TEMP cho **184 passed** trong 20,68 s (79 cases ItemCF, 105 regression khác).
Ruff check và git diff --check đạt.

| Phạm vi ItemCF | Statements | Branches |
|---|---:|---:|
| Toàn file | 210/213 (98,59%) | 59/62 (95,16%) |
| _build_similarity | 48/49 | 15/16 |
| score | 21/21 | 12/12 |
| save | 20/21 | 5/6 |
| load | 24/24 | 8/8 |
| _restore_similarity | 9/9 | 4/4 |

Combined coverage 97,82%. Ba nhánh chưa chạy là guard train axes vượt int32,
guard W nnz vượt int32 và phát hiện thư mục đích bị chiếm giữa staging và publish
(itemcf.py:38,184,256). Chưa dựng dataset khổng lồ hoặc race để đo các nhánh này.
Không loại trừ dòng khỏi coverage.

Smoke regression trên bản sao M02-B chỉ có manifest và train, giữ config L=50,
λ=10, B=256. Fingerprints dữ liệu giống M02-B. Ma trận v2 vẫn có 172.559 edges,
1.395.124 bytes, fingerprint
`93f80ba1e4e6b184c45fd10d447747bc0851a4d8c45b3840e28ca035ba7da35b`,
khớp chính xác artifact v1 trên bộ train này. Fit 0,835 s, peak process RSS 145,68 MiB,
save 0,091 s, restore 0,021 s, checkpoint 825.513 bytes. 32 user train và 113.210
candidate pairs, 13.016 supported; score maps và CSR buffers v2 giống trước/sau load.
Một lần đo trên CPU, không suy ra cải thiện tốc độ so với M02-B. Source SHA-256
`0ba943999756949d29798e22582235e282d2d5559d26a2249d87f1b5a47aba86`.
Không có validation/test labels thật trong input và không chạy metric benchmark.

Files M02-C thay đổi: `src/movie_rec/models/itemcf.py`, `tests/unit/test_itemcf.py`,
`tests/unit/test_itemcf_reference.py`, method note này. Config M02-B giữ nguyên.
Chưa tuning hay đánh giá chất lượng ranking trên ML-1M validation, chưa Content-based,
chưa profiling 20M, chưa thực thi tích hợp E01 vì PR #3 vẫn draft. Những quyết định
về metric benchmark/freeze còn thuộc review E01 và các bước sau. AI hỗ trợ xây oracle
độc lập về implementation, tìm và sửa tie defect, chạy tests và smoke; human verification
công thức, fixtures, kết quả và nghiệm thu M02-C còn pending.

## M02-D · Performance, memory & scalability audit

**Ready for M02-E, chờ TV1 review** · 20/12/2026. Preflight ở branch local
`feat/m02-itemcf`, HEAD/main `5bcd4097798a51e056aa7850c209a7dd919eea44`.
ItemCF version 2, SHA-256 source
`0ba943999756949d29798e22582235e282d2d5559d26a2249d87f1b5a47aba86`,
uv.lock SHA-256 `c547d70b824dfd0174392407f3bc7a512f887720a3de39b89c5cf4b2eb19e98d`.
Giữ công việc M02-A/B/C local, config mặc định L=50, λ=10, B=256.
Input là bản copy manifest và train/ từ M02-B, không có evaluation/.
Loader D03 kiểm checksum, processed fingerprint
`515f4540dd4f562784b410c8423befa2b8d0a2565d3a4790b35db1795a30cf9c`,
train split fingerprint
`9c660c3df74e284309999cbcfe3627bf32d7b472a9b612f28bd433a4cc190c3f`.
5.400 users × 3.662 items, 463.021 positives, khớp M02-C.

### Methodology và môi trường

Intel Core 5 210H, 12 logical CPUs, RAM OS báo 16.869.351.424 bytes (15,71 GiB),
Windows 11 build 26300, Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1.
Process benchmark CPU, không dùng RTX 4050. Các biến OMP_NUM_THREADS,
OPENBLAS_NUM_THREADS, MKL_NUM_THREADS, BLIS_NUM_THREADS, VECLIB_MAXIMUM_THREADS và
NUMEXPR_NUM_THREADS đặt 1 trong child trước import để kiểm soát thread backend.
Không đo số thread native thực tế.

[Script benchmark train-only](../../scripts/benchmark_itemcf_train.py) khởi động tuần tự
các Python process độc lập. Một full run mặc định warm-up (bỏ khỏi thống kê) làm ấm
OS file cache. Mỗi lượt đo tạo model mới, load/verify train riêng, đo fit bằng perf_counter
sau khi loader hoàn thành; không warm-up fit lại trong process đo để tránh high-water RAM
từ fit trước. Có 5 lượt default và 3 lượt cho mỗi sensitivity config, tổng 20 lượt đo.
Thay đổi một yếu tố mỗi lần và đảo thứ tự sensitivity ở round thứ hai.

Baseline RSS là current working set ngay trước fit. Peak trước fit và peak qua fit
là high-water working set lũy kế kể từ process startup, lấy từ Windows
GetProcessMemoryInfo. Peak toàn process bao gồm train loader, fit, score audit,
checkpoint, restore và so sánh state. Không trừ hai peak để suy ra chính xác allocation.
CSR storage tính bytes từ data/indices/indptr, khác working set.

Seed 42 chọn 128 train users có positive history và ít nhất một phim chưa rating.
`train.negative_pool` của D04 trả toàn bộ train catalog trừ mọi train observation
(kể cả rating thấp). Decode sang raw candidate IDs trước score. Tổng 454.030 candidate
pairs mỗi process. Warm-up score 8 user trong sample rồi đo từng query; p50/p95 lấy
trên tất cả sample timings của các process cùng config (640 default, 384 sensitivity).
Score-only loại thời gian chuẩn bị candidate pool và gọi `rank_candidates`; đo riêng
shared ranking K=20. Đây là train-only supported-ranking audit, không có nhãn relevance
thật, không suy user eligibility của validation/test hoặc tính NDCG. Hash tất cả score
maps và supported Top-20; cùng candidate và popularity train nên D04 fallback có
cùng đầu vào khi đổi B. Roundtrip so CSR buffers và score maps mọi sample trước/sau load.

Từ repo root trong môi trường đã sync lockfile, tái lập bằng cách copy **chỉ** manifest
và thư mục train/ vào thư mục mới. Ví dụ PowerShell:

```powershell
$source = 'data/processed/ml1m/warm_topk_v1'
$trainOnly = Join-Path $env:TEMP ('itemcf-perf-' + [guid]::NewGuid())
New-Item -Type Directory $trainOnly | Out-Null
Copy-Item -LiteralPath "$source/manifest.json" -Destination $trainOnly
Copy-Item -LiteralPath "$source/train" -Destination $trainOnly -Recurse
$env:PYTHONPATH = 'src'
.venv/Scripts/python.exe scripts/benchmark_itemcf_train.py $trainOnly |
    Set-Content -Encoding utf8 "$env:TEMP/itemcf-perf-results.json"
```

Script không đọc evaluation, tạo checkpoint tạm riêng cho mỗi process rồi giải phóng,
JSON chỉ chứa số tổng hợp, timings và hash, không có raw IDs.
Script SHA-256 `cda77b3a770b0ac61afe4472da803df25710d74894a69cd114e08b58f188b651`.

### Default performance

| Hạng mục | Median | Min | Max |
|---|---:|---:|---:|
| Load & verify train (s) | 0,235 | 0,222 | 0,257 |
| Fit (s) | **1,350** | 1,269 | 1,711 |
| Save checkpoint (s) | 0,119 | 0,113 | 0,133 |
| Load checkpoint (s) | 0,024 | 0,019 | 0,034 |
| Baseline RSS (MiB) | 125,86 | 125,74 | 126,26 |
| Peak trước fit (MiB) | 143,54 | 143,07 | 143,77 |
| RSS cuối fit (MiB) | 133,94 | 133,57 | 134,13 |
| Peak qua fit (MiB) | 143,54 | 143,07 | 143,77 |
| Peak toàn process (MiB) | 162,38 | 162,11 | 162,72 |

5 fit times (s): 1,337037; 1,350081; 1,352995; 1,710843; 1,268595.
Sample CV = sample standard deviation / mean = 12,46%, range 0,442 s.
Median score-only 4,093 ms/user, P95 7,274 ms; median shared ranking 0,403 ms,
P95 0,651 ms. 51.412 supported pairs trong 454.030 candidates cho sample.
CSR W 172.559 edges, 1.395.124 bytes (1,330 MiB) và checkpoint 825.513 bytes
(0,787 MiB). High-water qua fit bằng peak của loader ở cả 5 lượt, nên không thể
diễn giải là fit không cấp phát thêm memory. Baseline và fit-end current RSS khác
khoảng 8 MiB, bao gồm state và allocator; đây cũng không phải lượng bộ nhớ đỉnh riêng W.

### Resource sensitivity (λ=10)

| L | B | N | Fit median (s) | Fit min–max (s) | CV (%) | Peak qua fit max (MiB) | Peak process max (MiB) | W nnz | CSR (MiB) | Checkpoint (MiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 50 | 128 | 3 | 1,354 | 1,351–1,402 | 2,09 | 143,66 | 162,19 | 172.559 | 1,330 | 0,787 |
| 50 | 256 | 5 | 1,350 | 1,269–1,711 | 12,46 | 143,77 | 162,72 | 172.559 | 1,330 | 0,787 |
| 50 | 512 | 3 | 1,340 | 1,326–1,340 | 0,63 | 146,89 | 162,31 | 172.559 | 1,330 | 0,787 |
| 25 | 256 | 3 | 1,354 | 1,349–1,473 | 5,03 | 143,58 | 158,54 | 86.585 | 0,675 | 0,402 |
| 100 | 256 | 3 | 1,347 | 1,342–1,409 | 2,74 | 144,44 | 171,73 | 343.298 | 2,633 | 1,538 |
| 200 | 256 | 3 | 1,376 | 1,176–1,387 | 9,01 | 149,59 | 188,54 | 679.861 | 5,201 | 2,978 |

| L (B=256) | Score p50 (ms) | Score p95 (ms) | Save median (s) | Restore median (s) |
|---:|---:|---:|---:|---:|
| 25 | 3,774 | 5,285 | 0,080 | 0,023 |
| 50 | 4,093 | 7,274 | 0,119 | 0,024 |
| 100 | 4,785 | 10,497 | 0,224 | 0,039 |
| 200 | 6,005 | 17,981 | 0,341 | 0,052 |

Cả 11 process L=50 (B=128/256/512) tạo cùng fingerprint W
`93f80ba1e4e6b184c45fd10d447747bc0851a4d8c45b3840e28ca035ba7da35b`
và score/rank hash
`1e15f1861bfeb93dd0f98c595aa3aa9afd52e1279524fdff7f3afdd988ffda5d`.
Đây cũng là W đã kiểm chứng M02-C. L=200 tăng W storage khoảng 3,91 lần
và p95 score khoảng 2,47 lần so với L=50; fit gần nhau do vẫn tính co-count và
sort mọi row trước prune. Không suy kết luận về chất lượng recommendation từ
sensitivity này.

**Khuyến nghị giữ B=256.** B=512 chỉ thấp hơn default median khoảng 0,010 s,
nhỏ hơn variation đo được ở default, trong khi peak qua fit cao hơn khoảng 3 MiB.
B=128 có payload trần thấp hơn nhưng chưa giảm được process peak đáng kể.
Giữ L=50, λ=10 làm pilot, mọi lựa chọn theo quality thuộc bước sau.

### Scalability và memory bounds

Với U=5.400, I=3.662, P=463.021, dᵤ là số phim positive của u, đo
Σᵤdᵤ² = 87.080.081 (bao gồm diagonal contribution), max dᵤ=1.209.
Chi phí sparse co-occurrence xấp xỉ O(Σᵤdᵤ²), cộng setup/traversal sparse theo block.
Các contribution được cộng dồn vào 6.918.672 distinct directed off-diagonal edges
có overlap đã đo tại M02-A. Full sort mỗi row
tốn O(Σᵢ nᵢ log nᵢ); exact rational tie check chỉ dùng nhóm sát ngưỡng L.
Giảm L chủ yếu giảm storage O(IL), serialize và inference
O(C log I + |Hᵤ|L), không loại được công việc Gram/full sort hiện tại.

Production tạo int32 X CSR/CSC, tích từng B×I block sparse, giữ một row temporary
và các selected edges. Không cấp phát dense I×I hay full user-item score matrix.
M02-C test `test_sparse_fit_limits_product_blocks` được chạy lại và kiểm đúng
shapes sparse product đồng thời cấm toarray/todense trong fit. Chặn dense allocation
được đối chiếu thêm qua source; khi B≥I sản phẩm có thể là một Gram **sparse** cả
catalog. Payload CSR block trần (data int32 + indices int32) là 8BI bytes cộng
indptr, chưa tính SciPy accumulator/traversal, row temp, X, Python hoặc allocator.
Ở I=3.662, B=128/256/512 tương ứng 3,58/7,15/14,30 MiB bỏ indptr. Full dense
I² float32 khoảng 51,16 MiB, full CSR theo overlap M02-A khoảng 52,80 MiB.
Sau prune W chỉ 1,330 MiB ở default. Peak có thể bao gồm đồng thời các selected
row arrays và CSR cuối khi concatenate, nên không dùng riêng W làm budget fit.

**Dự báo 20M, chưa benchmark.** Theo [dataset decision](../03_datasets.md),
20M có khoảng 138.493 users, 27.278 catalog items và 20.000.263 ratings.
Giả định train 80% ratings, positive fraction khoảng 58% và toàn bộ axes ở train,
P≈9,26 triệu, mean d≈67. Uniform-degree lower bound P²/U≈0,619 tỷ contribution,
khoảng 7,1 lần workload ML1M. Nếu hệ số skew Σd²/(P²/U) giống ML1M (~2,19),
ước tính khoảng 1,36 tỷ (15,6 lần). Đây là scenario, không phải thời gian benchmark;
cutoff, skew thực, candidate density và sorting có thể khác đáng kể.

| Ước lượng payload 20M | Giá trị |
|---|---:|
| Full dense float32 I² | 2,77 GiB |
| B=256, block CSR trần | 53,28 MiB |
| Pruned W L=50, trần | 10,51 MiB |
| Pruned W L=200, trần | 41,73 MiB |
| Positive CSR uint8 bản gốc + history copy + int32 CSR/CSC | ~230 MiB |

Payload chưa gồm các arrays rating/observed/explicit, features, sparse workspace,
file verification và pipeline preparation. CPU sparse có triển vọng phù hợp nếu
giữ block và L hữu hạn trên máy 15,71 GiB, nhưng cần pilot riêng để xác nhận RSS
và thời gian thật; không ngoại suy peak process từ ML1M hoặc dùng RTX 4050 6GB như
điều kiện bắt buộc. Không tải/xử lý 20M, không thêm synthetic scaling benchmark
lớn do resource audit trên ML1M và bound theo I/B/P/L đã đủ cho phạm vi hiện tại.

Int32 signed limit 2.147.483.647. Co-count ≤ U, ML20M scenario U≈138k và
P≈9,26M nằm dưới limit. Block B×I với B=512 tối đa ~13,97M entries, W L=200
tối đa ~5,46M edges; kể cả I²≈744M nằm trong giới hạn chỉ số int32, nhưng memory
full Gram vẫn lớn. Code guard axes và pruned nnz trước cast, co-count dùng int32
trước multiplication. Với dataset lớn hơn cần kiểm thêm P, B×I và I×L trước fit,
vì SciPy có thể nâng index dtype hoặc cấp phát vượt budget trước guard W cuối.
Những guard cực trị chưa được stress test, như coverage M02-C đã ghi.

### Findings và regression

- Critical/High/Medium: không phát hiện performance blocker trên ML1M đã đo.
- Low: fit variability CV 12,46% ở default, chỉ 5/3 repeats; không đủ để coi
  chênh lệch median vài ms giữa các B là cải thiện có ý nghĩa.
- Low: peak working set gồm loader và audit, chưa có isolated allocator peak
  của Gram; 20M projection cần pilot trước khi quyết định sử dụng.
- Full pytest 184 passed (9,78 s), Ruff và git diff --check đạt.
  Không đổi code ItemCF, model version, config, D03/D04, M01 hay E01;
  SHA-256 source trùng M02-C. Files mới/cập nhật chỉ gồm script nhẹ và method note này
  trên các thay đổi local đã có.
- AI hỗ trợ đo, tổng hợp số liệu và dự báo; human verification thời gian, RAM,
  workload, bounds và quyết định nghiệm thu còn pending.

Dừng M02-D. Chưa tuning quality, benchmark validation/test, Content-based, 20M,
hoặc tích hợp PR #3. TV1 xem xét evidence trước M02-E.

## M02-E · Final integration và handover

TV1 đã chấp thuận M02-D. Phiên bản release candidate là `ItemCF.model_version="2"`,
artifact format `1`, shared contract `shared-data-v1`. Giữ pilot defaults
`neighborhood_size=50`, `shrinkage=10`, `block_size=256` trong constructor và
`configs/models/itemcf.json`. L và λ điều khiển neighborhood và shrinkage;
B điều khiển workspace của phép nhân sparse. Không chọn tham số theo relevance.

### Hướng dẫn tích hợp

- Dùng `load_train_bundle` của D04 và `ItemCF(**config["params"])`, sau đó
  `fit(train)`, `save(checkpoint)` và `ItemCF.load(checkpoint, train)`. Công thức,
  chi phí, quy trình fit và checkpoint được mô tả ở M02-B/C; tie ở ngưỡng L dùng
  so sánh rational như M02-C. Model version 1 bị từ chối, cần fit lại để tạo v2.
- Inference cộng dồn trọng số các cạnh đi ra từ positive history vào raw candidate
  IDs. D04 `recommend_with_fallback` lọc toàn bộ prior observations (kể cả rating
  thấp), xếp score giảm dần rồi raw ID tăng dần, sau đó bổ sung các candidate
  unsupported theo positive popularity train và raw ID tăng dần. Zero-positive
  items vẫn thuộc candidate catalog và có thể xuất hiện qua fallback.
- Trên main hiện tại, model API là `Recommender` và shared wrapper D04. Registry
  model và full experiment runner thuộc E01; khi E01 được merge, đăng ký `itemcf`
  với constructor hiện tại và đọc phiên bản `2` từ adapter. Chưa có registry/runner
  production trong main để sửa. Không cần đổi interface, schema, split hoặc M01.
- Checkpoint cần đủ cả ba file và TrainBundle tương thích (metadata, mapping và
  positive history). Không overwrite checkpoint; tạo thư mục mới khi retry.
- M02-D là benchmark tài nguyên **đã đo trên ML-1M**, với median fit 1,350 s,
  CSR 1,330 MiB và checkpoint 0,787 MiB. Phần dự báo 20M ở trên là tính toán
  theo giả định về kích thước và activity, cần pilot đo thực tế. Các giới hạn
  binary threshold, popularity bias, mất cạnh do pruning, warm cohort và giới hạn
  float32 vẫn áp dụng. Chưa có kết quả ranking quality ML-1M/20M.

### Tái lập end-to-end smoke (train-only)

Sau khi sync môi trường bằng `uv sync --locked --group dev --extra eda --extra pipeline`,
chạy đoạn Python dưới đây từ repo root với `uv run --locked --extra pipeline python`.
Input là prepared bundle chính đã có. Tạo bản copy cô lập chỉ chứa manifest và
train/, tự dọn checkpoint tạm khi kết thúc. EvaluationBundle mô phỏng chỉ có
prior=train.observed, không có relevance; tập user được chọn từ train để thử
interface, không đại diện cho cohort validation/test. K=20 chỉ phục vụ smoke;
thêm một query K lớn hơn số candidate supported để thực thi nhánh fallback.

```python
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from movie_rec.data.preparation import EvaluationBundle, Interactions
from movie_rec.data.prepared_io import array_fingerprint, load_train_bundle
from movie_rec.evaluation.recommendation import recommend_with_fallback, summarize_fallback
from movie_rec.models.itemcf import ItemCF

source = Path("data/processed/ml1m/warm_topk_v1")
config = json.loads(Path("configs/models/itemcf.json").read_text(encoding="utf-8"))
assert config["id"] == ItemCF.model_id
assert config["params"] == {"neighborhood_size": 50, "shrinkage": 10, "block_size": 256}
with TemporaryDirectory(prefix="itemcf-m02e-") as folder:
    root = Path(folder)
    isolated = root / "train-only"
    isolated.mkdir()
    shutil.copy2(source / "manifest.json", isolated)
    shutil.copytree(source / "train", isolated / "train")
    assert not (isolated / "evaluation").exists()
    train = load_train_bundle(isolated)
    model = ItemCF(**config["params"])
    assert model.model_version == "2"
    model.fit(train)
    checkpoint = root / "checkpoint"
    model.save(checkpoint)
    restored = ItemCF.load(checkpoint, train)
    matrix = restored.similarity
    for name in ("data", "indices", "indptr"):
        np.testing.assert_array_equal(getattr(model.similarity, name), getattr(matrix, name))
    degrees = np.diff(train.positive.indptr)
    eligible = np.flatnonzero((degrees > 0) & (np.diff(train.observed.indptr) < len(train.catalog_ids)))
    sample = np.random.default_rng(42).choice(eligible, size=32, replace=False)
    low_degree = eligible[np.argsort(degrees[eligible], kind="stable")[:16]]
    users = np.union1d(sample, low_degree).astype(np.int64)
    empty = pd.DataFrame(columns=["user_id", "item_id", "rating", "timestamp"])
    evaluation = EvaluationBundle(
        name="validation", mapping=train.mapping,
        ratings=Interactions.from_frame(empty, train.mapping),
        prior_observed=train.observed, relevant=csr_matrix(train.mapping.shape, dtype=np.uint8),
        eligible_users=users, statistics={}, dataset_id=train.dataset_id,
        protocol_id=train.protocol_id, processed_fingerprint=train.processed_fingerprint,
        metadata=train.metadata,
    )
    counts = dict(zip(train.catalog_ids, train.popularity.tolist(), strict=True))
    results = []
    for user in evaluation.eligible_user_ids:
        candidates = evaluation.candidate_ids(user)
        seen = set(evaluation.prior_observed_ids(user))
        assert set(candidates) == set(train.catalog_ids) - seen
        scores = model.score(user, candidates)
        assert scores == restored.score(user, tuple(reversed(candidates)))
        assert set(scores) <= set(candidates)
        assert all(np.isfinite(value) and value > 0 and counts[item] > 0
                   for item, value in scores.items())
        result = recommend_with_fallback(train, evaluation, restored, user, 20)
        assert result == recommend_with_fallback(train, evaluation, model, user, 20)
        expected = sorted(scores, key=lambda item: (-scores[item], item))[:20]
        fallback = sorted(set(candidates) - scores.keys(), key=lambda item: (-counts[item], item))
        assert result.model_items == tuple(expected)
        assert result.fallback_items == tuple(fallback[:20 - len(expected)])
        assert not (seen & set(result.item_ids))
        results.append(result)
    audit = summarize_fallback(results, evaluation)
    # Force fallback even if every sampled user has at least 20 supported items.
    user = evaluation.eligible_user_ids[0]
    candidates = evaluation.candidate_ids(user)
    scores = restored.score(user, candidates)
    k = min(len(scores) + 20, len(candidates))
    forced = recommend_with_fallback(train, evaluation, restored, user, k)
    expected = sorted(scores, key=lambda item: (-scores[item], item))
    fallback = sorted(set(candidates) - scores.keys(), key=lambda item: (-counts[item], item))
    assert forced == recommend_with_fallback(train, evaluation, model, user, k)
    assert forced.model_items == tuple(expected)
    assert forced.fallback_items == tuple(fallback[:k - len(expected)])
    assert forced.fallback_count > 0
    assert not (set(evaluation.prior_observed_ids(user)) & set(forced.item_ids))
    print(json.dumps({
        "processed_fingerprint": train.processed_fingerprint,
        "matrix_hash": array_fingerprint({name: getattr(matrix, name)
                                         for name in ("data", "indices", "indptr")}),
        "matrix_nnz": matrix.nnz,
        "audit": audit,
        "forced_fallback_k": k,
        "forced_fallback_count": forced.fallback_count,
    }, indent=2))
```

Các test toy M02-B/C kiểm riêng golden matrix, oracle, tie, low-rating exclusion,
fallback, version mismatch, corruption và train isolation. Khi dùng hệ thống với
evaluation thật, caller phải cung cấp EvaluationBundle do D04 loader xác minh,
eligible cohort thật và partition được ủy quyền. Smoke này chỉ xác minh kỹ thuật.

### Evidence M02-E (20/12/2026)

- Main local và remote cùng `5bcd4097798a51e056aa7850c209a7dd919eea44` tại preflight.
  SHA-256 model, lockfile và benchmark script giữ nguyên như M02-D. Không có thay đổi
  implementation sau review M02-D.
- ML-1M train-only smoke dùng cùng fingerprint train/processed với M02-D. CSR
  172.559 edges, hash `93f80ba1e4e6b184c45fd10d447747bc0851a4d8c45b3840e28ca035ba7da35b`.
  48 user mô phỏng, 170.626 candidate pairs, 16.048 supported (9,41%). 960
  recommendations tại K=20, tất cả từ model, 182 phim distinct. Query bổ sung K=147
  trả 127 model items và 20 fallback items. Candidate set, loại mọi prior rating,
  kiểm score khi đảo thứ tự candidates, CSR/score/recommendation trước và sau load,
  thứ tự model/fallback và tính duy nhất đều đạt. Không truy cập held-out labels thật.
- Tái lập benchmark script bằng **một** worker default trên Windows, cùng các biến
  thread bằng 1 như M02-D. Sau khi chuẩn bị `$trainOnly` như hướng dẫn M02-D, chạy
  `.venv/Scripts/python.exe scripts/benchmark_itemcf_train.py $trainOnly --worker 50 256`.
  454.030 candidate pairs, 51.412 supported, CSR 1.395.124 bytes, checkpoint 825.513 bytes;
  matrix hash và score/rank hash khớp M02-D (`1e15f1861bfeb93dd0f98c595aa3aa9afd52e1279524fdff7f3afdd988ffda5d`
  cho score/rank). Một lượt xác minh tái lập, không dùng làm thống kê performance mới.
- Full pytest 184 passed (12,07 s), gồm M01 và tất cả contract tests; chạy lại với
  `--basetemp` và `-o cache_dir=...` trỏ tới thư mục TEMP mới vì lần đầu gặp ACL
  của thư mục pytest cũ. Ruff check đạt, `uv lock --check --offline` đạt.
- AI hỗ trợ đối chiếu API, xác minh smoke và benchmark replay, chạy kiểm thử và
  cập nhật tài liệu. TV1 đã chấp thuận M02-D; human review M02-E, công thức, smoke
  và evidence release trong PR còn chờ TV1. Full E01 registry/runner, tuning,
  ranking-quality benchmark và pilot ML-20M vẫn chưa thực hiện trong M02.

## S02 — Đơn giản hóa checkpoint

Theo quyết định S01, ItemCF ghi trực tiếp ba file checkpoint vào thư mục mới hoặc
rỗng, tạo file độc quyền và ghi `parameters.json` cuối. Bỏ thư mục staging và
bước sao chép trung gian. Save gián đoạn có thể để lại thư mục chưa hoàn chỉnh,
loader sẽ từ chối và caller cần retry bằng thư mục mới.

Giữ nguyên loader, model version `2` và format `1`. Metadata D04 xác minh model
và bundle, checksum của matrix và metadata gắn các file với manifest, fingerprint
manifest bảo vệ cấu hình, fingerprint input xác minh mapping và positive history
thực tế. Giữ kiểm tra CSR, `allow_pickle=False` và toàn bộ integrity/freeze của E01.
Thuật toán, tham số mặc định, train-only fit, score và shared fallback giữ nguyên.

Kiểm chứng trên Python 3.12 với hai module `test_itemcf*.py` và ba module tích hợp
`test_e01_adapters.py`, `test_evaluator.py`, `test_usercf_e01.py`: 117 passed.
Ruff và git diff --check đạt. Dùng fixture toy có sẵn với cấu hình mặc định,
cấu hình tùy chỉnh và train không có positive, đối chiếu với commit S01
`58242158e2e2d1301d7dee05ebcc8a0b3fa2ed20`. CSR giống hệt, 168 so sánh score,
168 so sánh ranking và 16 so sánh shared wrapper (8 có fallback) đều khớp chính
xác, bao gồm nạp checkpoint cũ bằng loader mới và chiều ngược lại. `itemcf.py`
giảm từ 320 xuống 308 dòng. Evidence M02 phía trên thuộc triển khai lịch sử.
AI hỗ trợ sửa code và kiểm chứng local, TV1 cần review độc lập. Chưa chạy full
regression, benchmark lịch sử hay ML-20M. Không truy cập nhãn test thật.
