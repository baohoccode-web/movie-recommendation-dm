# M04 · EASE cho gợi ý phim Top-K

**M04-D.1 · TV2 bàn giao EASE, chờ review** · Model ID `ease` · phiên bản `1`.
Mục 1–13 ghi thiết kế trên mốc M03 `b21225f`. Mục 14 ghi triển khai trên
nhánh M04 từ main `86da8b8`. Mục 15–16 ghi review, sửa lỗi và kiểm tra
lại. Mục 17–19 ghi phép đo riêng và kết quả M04-C. Mục 20 ghi sửa lỗi checkpoint. Mục 21 tổng hợp bằng chứng bàn giao.

## 1. Câu hỏi nghiên cứu và nguồn

Trên cùng lịch sử positive train, EASE học quan hệ có hướng giữa các phim.
Mục tiêu là đo chất lượng xếp hạng so với POP trên ML-1M và chi phí của
ma trận trọng số đặc. Khi có kết quả chung ở X01, đối chiếu thêm ItemCF
và FP-Growth về NDCG@10, độ phủ, Novelty và mức dùng fallback.

Nguồn chính là Harald Steck (2019), *Embarrassingly Shallow Autoencoders
for Sparse Data*, WWW, tr. 3251–3257, [DOI](https://doi.org/10.1145/3308558.3313710),
[bài báo, §2–3 và Algorithm 1](https://arxiv.org/pdf/1905.03375).
Phương trình (1)–(8) là cơ sở cho mục 3. Dữ liệu, quy tắc thiếu tín hiệu,
checkpoint và quy trình pilot theo [D04](../15_shared_data_contract.md),
[E01](e01.md) và [giao thức nhóm](../06_evaluation.md).
Thiết kế dựa trên công thức công bố, chưa dùng mã nguồn tham chiếu bên ngoài.

## 2. Tám quyết định của TV2

| ID | Quyết định | Cách kiểm tra |
|---|---|---|
| A01 | EASE chuẩn trên positive train nhị phân, ridge L2, đường chéo bằng 0 | Giải ridge độc lập từng cột theo mục 7 |
| A02 | Giữ khóa JSON `lambda`, ánh xạ sang `regularization` trong adapter | Khởi tạo bằng đúng đường truyền tham số E01 và thử giá trị khác mặc định |
| A03 | Giữ điểm âm và 0 hợp lệ, bỏ đích zero-positive, user zero-positive trả mapping rỗng | Đối chiếu tập khóa và ranking ở mục 6 |
| A04 | CPU, Cholesky, tính và lưu trọng số float64 | Kiểm tra dtype, đường chéo, hướng cột và độ chính xác |
| A05 | Checkpoint v1 gắn với train D04 | So điểm và thứ tự sau reload, từ chối sai fingerprint |
| A06 | Lập dự toán trước fit, đo peak RSS toàn tiến trình trên máy ML-1M | Ghi RAM khả dụng, peak RSS, kích thước checkpoint và thời gian thực |
| A07 | Kiểm chứng bằng ví dụ tay, ridge từng đích, ca biên D04 và round-trip | Dùng tiêu chí mục 10 |
| A08 | Pilot một cấu hình λ = 500, so với POP trên primary | Cùng protocol, fingerprint và tập user ở từng K |

## 3. Mô hình và suy dẫn nghiệm

Gọi X có U hàng user và I cột phim. Xᵤᵢ = 1 khi user u đánh giá phim
i từ 4 sao trong train. Hệ số Bᵢⱼ đo đóng góp của phim nguồn i vào điểm
phim đích j. Điểm dự đoán là tổng các hàng của B ứng với phim user thích.
Mỗi cột của B học cách tái tạo một phim dựa vào các phim còn lại.

$$
\min_{B}\ \|X-XB\|_F^2 + \lambda\|B\|_F^2,
\quad \operatorname{diag}(B)=0,\quad \lambda>0.
$$

Ràng buộc đường chéo loại đường truyền trực tiếp từ một phim về chính nó.
Đặt C = XᵀX, G = C + λI với I trong biểu thức này là ma trận đơn vị.
Với mọi vectơ v khác 0, vᵀGv = ‖Xv‖² + λ‖v‖² > 0. Do đó G xác định
dương ngay cả khi X có cột lặp hoặc rỗng. Đặt P = G⁻¹.

Thêm nhân tử Lagrange cho từng phần tử đường chéo. Điều kiện dừng với
ma trận chéo D chứa các nhân tử cho GB = C − D. Nhân bên trái với P
cho B = I − P(λI + D). Điều kiện Bⱼⱼ = 0 suy ra λ + Dⱼⱼ = 1/Pⱼⱼ.
Vì P xác định dương nên mẫu số dương.

$$
B_{ij}=\begin{cases}0 & i=j \\ -P_{ij}/P_{jj} & i\ne j\end{cases}
\qquad s_{uj}=\sum_{i:X_{ui}=1}B_{ij}.
$$

Chuẩn hóa theo **cột đích j**. P đối xứng nhưng B có thể bất đối xứng.
Giữ dấu của hệ số vì một phim có thể giảm điểm dự đoán sau khi xét các
phim còn lại. Điểm dùng trực tiếp cho ranking, không diễn giải là xác suất.

## 4. TrainBundle và cấu hình

Dùng `load_train_bundle` trên `data/processed/ml1m/warm_topk_v1`.
Theo [khảo sát train M03, mục 4](fpgrowth.md), bundle primary có
5400 user, 3662 phim, 463021 positive và 4 user có hàng positive rỗng.
Mốc fingerprint là `515f4540dd4f562784b410c8423befa2b8d0a2565d3a4790b35db1795a30cf9c`.
Khi tái lập cần đối chiếu metadata và kích thước từ bundle thực dùng.

- Giữ nguyên trục user và phim của D04. Tạo bản sao CSR cho lịch sử fit.
  Ép `train.positive` từ uint8 sang float64 **trước** phép nhân Gram.
  Ép sau phép nhân có thể giữ lại count đã tràn ở 256.
- Dùng lịch sử positive train để score cả khi đánh giá về sau. Rating dưới
  ngưỡng vẫn thuộc prior của E01. Model chỉ nhận train khi fit và load.
- [Cấu hình](../../configs/models/ease.json) chứa `params.lambda = 500`.
  [Runner](../../src/movie_rec/experiments/runner.py) khởi tạo bằng
  `adapter(**config["model"]["params"])`. Vì `lambda` là từ khóa Python,
  adapter nhận khóa qua mapping tham số, kiểm tra rồi lưu giá trị nội bộ
  `regularization`. Chỉ chấp nhận khóa đã định nghĩa. Khi thiếu khóa dùng
  mặc định 500. Với giá trị truyền vào, yêu cầu số thực hữu hạn dương,
  loại bool, chuỗi và null. Ghi lại giá trị hiệu lực dưới khóa `lambda`.

## 5. Kiến trúc và giả mã

### Fit

1. Xác nhận metadata D04, mapping và kích thước positive. Chuẩn bị trạng
   thái mới độc lập, gồm lịch sử, mapping, mặt nạ cột có positive và metadata.
2. Ước tính RAM theo số phim trước khi tạo ma trận đặc. Tính C trên CSR
   đã đổi dtype. Đối chiếu đường chéo với popularity train.
3. Chuyển C sang dense float64 và cộng λ vào đường chéo. Kiểm tra mọi
   phần tử đường chéo mới hữu hạn và lớn hơn giá trị trước khi cộng.
   Báo lỗi nếu λ bị làm tròn mất ở bất kỳ phần tử nào. Phân rã Cholesky
   G một lần và báo lỗi rõ ràng nếu phân rã thất bại. Giải GP = I bằng
   hai phép giải tam giác cho mỗi vế phải.
4. Có thể chia vế phải thành khối cột để giảm bộ nhớ tạm. Với khối J,
   giải GY = I[:,J]. Tại cột cục bộ k ứng với j = J[k], lấy mẫu số Y[j,k],
   kiểm tra hữu hạn và dương, rồi ghi −Y[:,k]/Y[j,k] vào B[:,j].
5. Đặt đường chéo B bằng 0 chính xác, kiểm tra hữu hạn. Chỉ thay trạng
   thái đang dùng sau khi tất cả kiểm tra đạt. Refit lỗi giữ bản tốt trước đó.

### Score

1. Yêu cầu trạng thái đã fit hoặc load. Kiểm tra user và candidate raw IDs
   qua mapping D04, báo lỗi ID lạ. Candidate rỗng trả mapping rỗng.
2. Lấy các chỉ số positive train của user. Nếu hàng rỗng, trả mapping rỗng.
3. Cộng các hàng B theo thứ tự chỉ số CSR để có vectơ điểm dài I.
   Có thể dùng tích một hàng CSR với B để tránh copy toàn bộ hàng được chọn.
4. Lấy các cột candidate có positive train. Trả raw ID và điểm hữu hạn,
   giữ cả điểm 0 và điểm âm. Báo lỗi nếu phép tính sinh NaN hoặc vô cực.

## 6. Chính sách D04 và E01

Khai báo `ModelCapabilities(False)`. Với user có positive train, phim có
ít nhất một positive train được chấm kể cả khi tổng bằng 0 do triệt tiêu
hoặc tách rời. Phim zero-positive vẫn trong catalog và được bỏ khỏi mapping
điểm. Candidate score coverage đếm các khóa có điểm, kể cả điểm bằng 0.

E01 loại mọi phim đã rating trong train cho validation. Ở test được duyệt
sau này, prior còn gồm rating validation. Xếp các phim có điểm theo điểm
giảm rồi raw ID tăng, nối ứng viên còn thiếu theo popularity giảm rồi ID
tăng. Phim điểm âm vẫn đứng trước phần fallback. Trả danh sách ngắn khi
candidate ít hơn K. Dùng các diagnostic chung của E01. NoRuleRate thuộc M03.

Kiểm thử adapter truyền candidate trực tiếp theo raw ID và kiểm tra tập
khóa cùng giá trị điểm. Kiểm thử tích hợp dựng prior với một rating dưới
4 sao, ghi nhận tuple mà E01 truyền vào scorer và xác nhận phim đó đã bị
loại. Với ca D = 0, B = −1/8 và E zero-positive đều chưa thấy, adapter trả
hai khóa D và B. E01 trả D, B, E ở K = 3, đúng một slot fallback cho E.

## 7. Ví dụ tính tay và đối chứng độc lập

### 7.1. Hai giỏ với ba phim, λ = 1

User 1 thích A và B, user 2 thích A và C. Theo thứ tự A, B, C ta có

$$
X=\begin{pmatrix}1&1&0\\1&0&1\end{pmatrix},\quad
G=\begin{pmatrix}3&1&1\\1&2&0\\1&0&2\end{pmatrix},\quad
P=\frac18\begin{pmatrix}4&-2&-2\\-2&5&1\\-2&1&5\end{pmatrix}.
$$

Nhân G với tử số của P cho 8I. Chia từng cột theo công thức mục 3 cho

$$
B=\begin{pmatrix}0&2/5&2/5\\1/2&0&-1/5\\1/2&-1/5&0\end{pmatrix}.
$$

Hệ số A → B bằng 2/5, B → A bằng 1/2. Đổi chiều sẽ làm sai kết quả.
User 1 còn ứng viên C với điểm 2/5 − 1/5 = 1/5. User 2 còn B với cùng
điểm. Cả hai user nhận một phim nếu yêu cầu K = 5 trên catalog này.

**Đối chứng cột B.** Bỏ cột B khỏi X, lấy A và C làm biến giải thích.
Hệ ridge là 3a + c = 1 và a + 2c = 0, suy ra a = 2/5, c = −1/5.
Tổng quát, với từng j, bỏ cột j để tạo Z, rồi giải bài toán bình phương
tối thiểu trên ma trận ghép dọc Z và √λI, đích ghép X[:,j] với các số 0.
Dùng QR hoặc SVD cho fixture nhỏ để độc lập với đường Cholesky của adapter.
Chèn 0 vào vị trí j, so toàn bộ cột và điểm từng user.

### 7.2. Ca biên cho ranking và tràn số

| Đầu vào | Kết quả kỳ vọng |
|---|---|
| Ba giỏ {A,B}, {A,C}, {C}, λ = 1 | Với đích B, hệ 3a + c = 1, a + 3c = 0 cho a = 3/8, c = −1/8. User chỉ thích C nhận điểm B âm |
| Thêm giỏ độc lập {D} và phim E chỉ có rating thấp vào ví dụ ba giỏ | User chỉ thích C nhận D = 0, B = −1/8, E bị omit. Với candidate D, B, E và K = 3, E01 trả D, B, E nếu các phim đều chưa thấy |
| 300 user cùng thích A và B, λ = 1 | C có bốn phần tử bằng 300, mỗi hệ số ngoài đường chéo bằng 300/301 dù X có hai cột giống nhau |
| User chỉ có rating thấp | Hàng positive rỗng, mapping điểm rỗng. User này nằm ngoài cohort warm chính |
| Hai ứng viên cùng điểm và raw ID thưa, đảo thứ tự đầu vào | Ranking theo raw ID tăng dần, giữ đúng tập khóa sau giải mã |

## 8. Checkpoint và vòng đời

Đề xuất lưu trong thư mục mới hoặc rỗng, tránh ghi đè file có sẵn.

| File | Nội dung và xác minh |
|---|---|
| `model_metadata.json` | Metadata từ train D04, ID ease và version 1 |
| `ease.json` | λ thực dùng, kích thước, dtype, phiên bản, fingerprint đầu vào, SHA-256 của trọng số và checkpoint_hash theo mục 16 |
| `weights.npy` | B float64 kích thước I × I, đọc với pickle tắt |

Load kiểm tra `ModelArtifactMetadata.load_for_train` trước khi đọc trạng thái.
Xác minh cấu hình, checksum, shape, dtype, giá trị hữu hạn và đường chéo
bằng 0. Dựng lại mapping, lịch sử và mặt nạ từ train tương thích. Không fit
lại khi load. Kiểm tra điểm, tập khóa và Top-K sau round-trip. Sai protocol,
fingerprint, version, file thiếu hoặc hỏng phải bị từ chối trước scoring.

M04-B nghiệm thu save/load riêng của adapter. M04-C cập nhật
`verify_evidence` để yêu cầu cả `checkpoint/ease.json` và
`checkpoint/weights.npy` trong inventory khi xác minh run EASE. Trước
freeze, đối chiếu version, λ hiệu lực với config run và SHA-256 của
weights với inventory. Với fixture tổng hợp, kiểm tra round-trip qua
validation, freeze và frozen evaluation. Thử cả inventory đã cập nhật
nhưng thiếu mỗi file hoặc có metadata sai. Các run sai phải bị từ chối
trước freeze.

## 9. Chi phí và điều kiện chạy

Với dᵤ phim positive mỗi user, chi phí tạo Gram phụ thuộc tổng dᵤ².
Phân rã và giải toàn bộ cột có chi phí bậc ba theo số phim. Bộ nhớ đặc
bậc hai. Score một user theo cách trên cần khoảng dᵤ × I phép cộng.

Với 3662 phim, một ma trận vuông float64 cần 8 × 3662² byte, khoảng
102.3 MiB. Hai buffer đặc cần khoảng 204.6 MiB. Peak RSS còn gồm CSR,
bản sao, workspace BLAS và tiến trình Python. Các số này là dự toán.

| Bước | Bộ nhớ cần tính vào dự toán |
|---|---|
| Tạo Gram | CSR float64, Gram sparse và ma trận dense trong lúc chuyển đổi |
| Phân rã | Gram dense, factor Cholesky và bản sao nếu thư viện cấp phát thêm |
| Giải và chuẩn hóa | Factor, B đang ghi và các buffer vế phải/nghiệm cỡ I × số cột khối |
| Refit | Các buffer fit cùng trọng số và lịch sử của model cũ đến khi thay trạng thái |
| Save và load | Trọng số đang lưu hoặc đọc, lịch sử và buffer I/O thực tế |

Ghi rõ giả định chia sẻ bộ nhớ và bản sao. Khi giải theo khối chỉ tính
tiết kiệm ở vế phải và nghiệm tạm. Đo peak RSS trong tiến trình chạy riêng,
ghi RAM khả dụng, kích thước khối, backend và số luồng BLAS nếu xác định được.

Trước pilot ghi RAM khả dụng, kích thước thực, dtype, số buffer và khối
vế phải dự kiến. Nếu bộ nhớ khả dụng không đủ cho dự toán và phần dự phòng
của máy, dừng trước khi cấp phát, giảm khối hoặc đổi máy. Ghi peak RSS
thực đo cho fit, thời gian fit, score, save/load và dung lượng checkpoint.
Ngân sách cụ thể phụ thuộc máy chạy. ML-20M cần dự toán riêng ở X03.

## 10. Tiêu chí nghiệm thu trước và sau M04-B

**Trước M04-B**, dùng tám quyết định mục 2 và các điều kiện trong bảng
làm tiêu chí triển khai. Mục 12 ghi bằng chứng đã chạy và cách xác nhận
lại fixture. Kiểm tra hướng cột, phân số, dữ liệu train-only, đường truyền
khóa lambda và quy tắc điểm âm, 0, thiếu tín hiệu khi review fixture.

| Mốc | Kiểm tra phải thực hiện | Điều kiện đạt |
|---|---|---|
| B · số học | Ví dụ tay, ridge độc lập, cột lặp, count 300, hoán vị mapping | Đường chéo đúng 0. Hệ số và điểm trên fixture nhỏ float64 khớp với atol 1e−12, rtol 1e−10 |
| B · cấu hình | Mặc định 500, tham số JSON 100 qua cùng kiểu gọi của E01, khóa sai, giá trị sai kiểu, âm, 0, NaN, vô cực và λ = 1e−50 với cột count 300 | Override tạo trọng số khác mặc định, lưu và khôi phục đúng λ. Từ chối đầu vào sai và trường hợp λ mất khi cộng |
| B · D04 | ID lạ, ID thưa, phim zero-positive, user rỗng, candidate rỗng, điểm âm và 0 | Adapter giữ đúng tập raw ID và trả điểm hữu hạn |
| B · trạng thái | Trước fit, refit lỗi, thay đổi input sau fit, save/load, checkpoint sai | Trạng thái hợp lệ được bảo toàn, reload tái hiện kết quả |
| C · E01 | Fixture tổng hợp validation/frozen evaluation, prior có rating thấp, điểm âm và 0, K lớn, checkpoint thiếu hoặc sai | Đúng candidate và cohort, đúng fallback. Từ chối artifact sai trước freeze |
| C · ML-1M | Smoke ba độ dài lịch sử, đo RAM, kiểm tra reload, pilot cùng POP | Có số đo và provenance, cohort khớp từng K, không rò rỉ nhãn |
| D · bàn giao | Review diff, pytest, Ruff, lockfile, tài liệu, CI và reviewer | Ghi kết quả thực tế, giới hạn và xác nhận của nhóm trước merge |

Dung sai số học áp dụng cho hệ số và điểm. Fixture kiểm tra thứ tự dùng
hai ca riêng gồm điểm cách nhau rõ và điểm bằng nhau chính xác. Dùng raw
ID tăng dần khi hòa đúng theo E01. Giữ giá trị score gốc khi xếp hạng.

## 11. Tái lập pilot và phạm vi X01

Sau khi đăng ký E01 và được phép chạy pilot, dùng môi trường locked có
extras eda và pipeline, đọc bundle primary đã chuẩn bị. Chạy module
`movie_rec.evaluation` với thư mục `data/processed/ml1m/warm_topk_v1`
và `--model ease`. Kiểm tra cấu hình run, checkpoint và λ sau load.
Đối chiếu POP cùng giao thức, fingerprint, tập raw user ID ở từng K và
phiên bản evaluator tương thích. Ghi commit, môi trường, run ID, thời gian,
peak RSS, kích thước checkpoint và cách tái lập. Giữ artifact ở local.

Pilot dùng λ = 500 một lần trên validation. Báo Precision, Recall, NDCG,
Novelty, coverage trước/sau fallback, tỷ lệ user fallback và candidate
score coverage tại K = 5, 10, 20. NDCG@10 là metric chính. Tách kết quả
warm cohort khỏi nhận định về cold-start. Tính đúng và khả năng tái lập
là tiêu chí nghiệm thu kể cả khi NDCG@10 thấp hơn POP.

Lưới đề xuất X01 là λ ∈ {100, 500, 1000}. Nhóm duyệt lưới và quy tắc hòa
trước tuning. Tính pilot vào ngân sách nếu dùng để chọn cấu hình. Chỉ mở
test sau khi nhóm chọn và freeze cấu hình theo quy trình E01.

## 12. Bằng chứng đối chứng M04-A.1

Phép thử trong bộ nhớ dùng 35 fixture gồm hai ví dụ giỏ phim ở mục 7,
ma trận 300 × 2 toàn số 1 và 32 ma trận nhị phân 20 × 8. Các ma trận
ngẫu nhiên dùng NumPy `default_rng(404)` và ngưỡng xác suất 0.25.
Chạy từng fixture với λ thuộc {1, 100, 500, 1000}. Một đường tính dùng
Cholesky để giải hệ Gram và chuẩn hóa theo cột. Đường đối chứng dùng
`numpy.linalg.lstsq` trên bài toán ridge tăng cường, bỏ từng cột đích.
So toàn bộ B và XB với dung sai mục 10.

Cả 140 phép đối chiếu đều đạt. Sai lệch tuyệt đối lớn nhất trên hệ số
và điểm là 3.4139358007223564 × 10⁻¹⁵. Nhân ma trận CSR uint8 với
300 đồng xuất hiện cho count 44. Với hai cột cùng count 300 và
λ = 1e−50, đường chéo float64 vẫn là 300 dù Cholesky trả kết quả trong
lần đối chứng. Hai ca này đưa trực tiếp vào tiêu chí M04-B.

Đây là kết quả từ fixture tổng hợp, chưa có adapter EASE, peak RSS thực
đo hay pilot ML-1M.

## 13. Nguồn gốc và trạng thái review

TV2 chốt A01–A08. AI hỗ trợ đọc bài báo, đối chiếu hợp đồng, suy dẫn,
tính ví dụ, đối chứng và soạn kế hoạch nghiệm thu. M04-A.2 đã xử lý sáu
phát hiện tại các mục 5, 6, 8, 9, 10 và 12. Reviewer con người còn cần
xác nhận nguồn, phép tính và fixture. M04-A.2 chưa có kết quả chạy model.

## 14. M04-B · Adapter và regression trên dữ liệu tổng hợp

[EASE](../../src/movie_rec/models/ease.py) dùng Cholesky và giải theo khối
256 cột trên CPU. B lưu float64. Adapter sao chép mapping, lịch sử positive
và mặt nạ phim được hỗ trợ. Khi refit lỗi, trạng thái đã fit trước đó vẫn
dùng được. Checkpoint theo mục 8 bổ sung fingerprint của các raw ID và
cấu trúc CSR để phát hiện lịch sử khác dù metadata giống nhau.

[Bộ test](../../tests/unit/test_ease.py) đối chiếu trọng số đọc từ checkpoint
với ridge từng cột và kiểm tra điểm qua API công khai ở bốn giá trị λ.
Fixture 259 phim đặt ba phim positive tại cột 0, 256, 258 để kiểm tra cả
khối cuối ngắn. Các ca khác gồm count 300, λ mất khi cộng, score âm và 0,
fallback, refit lỗi, gián đoạn ghi trọng số và checkpoint hỏng.

Tái lập ở repo root với môi trường locked có extras eda và pipeline.

```powershell
.venv/Scripts/python.exe -m pytest -q tests/unit/test_ease.py
.venv/Scripts/python.exe -m pytest -q --tb=short --basetemp "artifacts/t-$([guid]::NewGuid().ToString('N').Substring(0,10))" -o cache_dir=artifacts/m04-pytest-cache
.venv/Scripts/ruff.exe check .
uv lock --check
uv pip check
```

Trên Windows, 26 test EASE đạt và toàn bộ 385 test đạt trong 17.96 s.
Ruff, kiểm tra lockfile và dependency đạt. Nhánh này dùng bộ test của
main trước khi tích hợp PR #8. AI hỗ trợ triển khai và kiểm thử. Reviewer
con người cần đối chiếu fixture và bằng chứng. M04-C sẽ đăng ký E01,
kiểm tra evidence trước freeze và đo trên ML-1M.

## 15. M04-B.1 · Review và đối chứng độc lập

Hai regression đã tái hiện trước sửa trên fixture tổng hợp. Đổi riêng
λ từ 500 thành 100 trong ease.json khiến loader cũ báo λ = 100 nhưng
trả điểm −3.96821 × 10⁻⁶, trong khi fit mới ở 100 cho −9.61261 × 10⁻⁵.
Tổ hợp candidate gồm NumPy uint64 và Python int hợp lệ có thể bị NumPy
chuyển thành float64 trong bước encode và gây TypeError.

Để đối chứng B.1 và lặp lại ở B.2, dùng CPU, đặt OPENBLAS_NUM_THREADS
bằng 4 trước khi khởi động Python. Chỉ đọc train primary ở mục 4 với
λ = 500. Dựng X float64 từ các chỉ số rating train ≥ 4 và so từng phần
tử với positive CSR. X có 5400 hàng, 3662 cột, 463021 positive, 4 hàng
rỗng và 193 cột rỗng. Fingerprint khớp mục 4.

1. Fit adapter, lưu checkpoint vào thư mục tạm, nạp lại với cùng train.
   Đọc B từ weights.npy, kiểm tra hữu hạn và đường chéo đúng 0.
2. Tính C = XᵀX độc lập bằng phép nhân dense. Kiểm tra điều kiện dừng
   trên toàn bộ 13406582 hệ số ngoài đường chéo của (C + 500I)B − C.
   Ngưỡng sai số tuyệt đối cho phần dư là 10⁻⁸.
3. Với cột j tại các chỉ số 0, 255, 256, 2620 (phổ biến nhất), 3661,
   đặt S là các chỉ số còn lại. Giải hệ (C[S,S] + 500I)b = C[S,j]
   bằng LU qua numpy.linalg.solve. So b với B[S,j] theo dung sai mục 10.
4. Tính XB theo khối 128 user. Với mỗi user, loại mọi phim đã rating
   trong train. Kiểm tra tập khóa theo mặt nạ positive mục 6, so điểm
   với XB (sai số tuyệt đối dưới 10⁻¹⁰) và so chính xác mapping trước
   và sau reload. Ở B.2, truyền user và candidate đầu dưới dạng uint64
   cho bản reload, các candidate còn lại là Python int.

| Đối chứng | B.1 và B.2 |
|---|---:|
| Phần dư lớn nhất ngoài đường chéo | 1.137 × 10⁻¹² |
| Sai lệch hệ số lớn nhất trên 5 cột giải LU | 7.971 × 10⁻¹⁶ |
| Tổng điểm được so trên 5400 user | 17919303 |
| Điểm âm / điểm đúng 0 | 7516642 / 0 |
| Sai lệch lớn nhất với XB | 1.665 × 10⁻¹⁵ |
| Mapping sai sau reload | 0 |

Đường kiểm tra XB dùng trọng số từ checkpoint. Bước 2 và 3 kiểm tra
riêng tính đúng của trọng số. Đây là đối chứng train, chưa đo ranking
trên validation. Ở B.2 fit mất 1.612 s, peak RSS đến sau fit khoảng
524.04 MiB gồm cả X dense của chương trình đối chứng. Checkpoint tạm
có tổng kích thước 107283219 byte. Các số đo chỉ mô tả lần kiểm tra này.

## 16. M04-B.2 · Sửa lỗi và regression

- **B1-01.** Save tính `checkpoint_hash` bằng `canonical_hash` của toàn
  bộ nội dung ease.json trước khi thêm chính trường này. Load kiểm tra
  lại rồi xác minh SHA-256 của weights.npy và fingerprint train. Đổi
  riêng λ trong checkpoint ML-1M tạm đã bị từ chối. Cơ chế phát hiện
  ghép nhầm hoặc sửa riêng từng trường. M04-C vẫn phải đối chiếu config
  run theo mục 8. Giữ version 1 trong giai đoạn phát triển, checkpoint
  thử nghiệm B.1 thiếu trường mới cần tạo lại.
- **B1-02.** Chuẩn hóa từng ID nguyên sang Python int trước encode, kiểm
  tra phạm vi signed int64, loại bool và số thực. Test đảo thứ tự và
  trộn int32, int64, uint64 với int.
- **B1-03.** Giả lập lỗi giữa lúc ghi từng file JSON, xác nhận rollback,
  retry và reload thành công. Kiểm tra thêm hash thiếu, sai và tráo
  sidecar giữa hai cấu hình.
- **B1-04.** Với candidate 60, 50, 40, 20, hai phim điểm 0 đứng theo
  thứ tự 40, 60 trước phim 20 có điểm −1/8 và phim 50 do fallback.

Chạy lại các kiểm tra mục 14 trên nhánh M04. 34 test EASE đạt, toàn
bộ 393 test đạt trong 20.35 s. Ruff, uv lock và uv pip check đạt.
AI hỗ trợ tái hiện, sửa lỗi và đối chứng. Reviewer con người cần xác
nhận phép tính, fixture và bằng chứng trước bàn giao.

## 17. M04-C · RAM và thời gian train-only

Ngày 22/12/2026 UTC, chạy tuần tự ba cặp tiến trình Python mới trên Windows
11, Intel64 Family 6 Model 158, Python 3.12.10, NumPy 2.5.5, SciPy 1.18.1.
Đặt OPENBLAS_NUM_THREADS=4 trước khi tạo tiến trình. Đây là cấu hình yêu
cầu, chưa đo số luồng hoạt động thực tế. RAM khả dụng nhỏ nhất trước sáu
lượt là 8897280 KiB, vượt mức yêu cầu 2 GiB. Ngân sách peak RSS là 1 GiB.

Mỗi tiến trình nạp train mục 4. Tiến trình đầu fit λ = 500, khối 256 cột
và save. Tiến trình tiếp theo load cùng checkpoint. Cả hai chấm ba user
train có positive theo thứ tự ổn định tăng dần số positive, chọn vị trí
đầu, giữa (n div 2) và cuối. Loại toàn bộ rating train trước khi score.
Ba tập candidate có 3657, 3557 và 2255 phim. Tiền tố canonical_hash của
ba mapping điểm là f3d4233ffceb5136 ở cả sáu lượt. Mỗi checkpoint chiếm
107283219 byte, lưu local dưới artifacts/m04-42448b60/{1,2,3}.

| Thao tác | Lần 1 (s) | Lần 2 (s) | Lần 3 (s) | Trung vị (s) | Min–max (s) |
|---|---:|---:|---:|---:|---:|
| Nạp train trước fit | 0.495516 | 0.300358 | 0.237154 | 0.300358 | 0.237154–0.495516 |
| Fit | 1.729161 | 1.707582 | 1.596078 | 1.707582 | 1.596078–1.729161 |
| Save | 1.058728 | 0.985047 | 1.028036 | 1.028036 | 0.985047–1.058728 |
| Nạp train trước load | 0.238229 | 0.230860 | 0.267718 | 0.238229 | 0.230860–0.267718 |
| Load | 0.293267 | 0.298016 | 0.333190 | 0.298016 | 0.293267–0.333190 |
| Score ba user sau load | 0.013994 | 0.013373 | 0.014324 | 0.013994 | 0.013373–0.014324 |

Đo thời gian bằng perf_counter, RSS bằng peak_rss_bytes của E01. Peak RSS
tích lũy sau fit và sau save bằng nhau từng lượt (372.07, 371.81, 372.32
MiB). Sau load và sau score lần lượt là 260.61, 260.59, 260.43 MiB cho
ba tiến trình còn lại. Các giá trị gồm chi phí nạp bundle và thư viện.

## 18. Tích hợp và pilot E01

Runner đăng ký ease v1. Verifier yêu cầu ease.json và weights.npy, kiểm tra
checkpoint_hash, version, params và checksum với config cùng inventory.
Fixture λ = 100 khôi phục điểm 1/102. Test tổng hợp xác nhận freeze, reload
và từ chối thiếu file, sai version, params, checksum hoặc thiếu checkpoint_hash
kể cả khi cập nhật inventory. Toàn bộ 401 test đạt trong 21.87 s, Ruff,
uv lock và uv pip check đạt. Chạy lại kiểm tra theo mục 14.

Hai lượt validation độc lập dùng cùng bundle primary mục 4, cùng môi trường
và working tree M04-C chưa commit trên HEAD 86da8b8. Source hash thực chạy
là `2769e772a9bac3a4ce6d072500b591a267f0ba2d051b49f39fd1161ee8075c11`.
Lock hash và phiên bản package nằm trong manifest. Hai run local tính từ
`artifacts/ml1m/warm_topk_v1/` là `ease/20261222T124932Z-0daa97274e2c`
và `pop/20261222T124941Z-9611a77af806`. RAM khả dụng trước mỗi lượt trên
8 GiB. Tái lập từ repo root với môi trường locked theo hai lệnh sau.

```powershell
$env:OPENBLAS_NUM_THREADS='4'
.venv/Scripts/python.exe -m movie_rec.evaluation data/processed/ml1m/warm_topk_v1 --model ease
.venv/Scripts/python.exe -m movie_rec.evaluation data/processed/ml1m/warm_topk_v1 --model pop
```

| Model | K | Precision | Recall | NDCG | Novelty (bit) | Phim phân biệt | Coverage trước và sau |
|---|---:|---:|---:|---:|---:|---:|---:|
| EASE | 5 | 0.129675 | 0.042357 | 0.139359 | 8.886929 | 391 | 10.677% |
| POP | 5 | 0.122358 | 0.027832 | 0.130589 | 8.040860 | 82 | 2.239% |
| EASE | 10 | 0.114837 | 0.075523 | 0.136307 | 9.043101 | 537 | 14.664% |
| POP | 10 | 0.113618 | 0.047749 | 0.126124 | 8.187647 | 121 | 3.304% |
| EASE | 20 | 0.099492 | 0.117277 | 0.137572 | 9.239435 | 724 | 19.771% |
| POP | 20 | 0.097663 | 0.084029 | 0.123436 | 8.391963 | 184 | 5.025% |

EASE chấm 1585399/1680231 lượt ứng viên (94.356%), POP chấm 100%.
Cả hai dùng 0 user và 0 slot fallback ở từng K (tổng 2460, 4920 và
9840 vị trí). So từng user ở NDCG@10, EASE cao hơn ở 147, bằng ở 228,
thấp hơn ở 117. Chênh lệch macro trước làm tròn là +0.01018336 (+8.07%).

| Model | Fit (s) | Recommend (s) | Evaluation gồm recommend (s) | Peak RSS (MiB) | Checkpoint (byte) |
|---|---:|---:|---:|---:|---:|
| EASE | 1.606961 | 5.771560 | 6.214130 | 372.625 | 107283219 |
| POP | 0.000351 | 4.905455 | 5.342511 | 158.156 | 36588 |

## 19. Xác minh và giới hạn

Hai run qua verify_validation, bao gồm tính lại macro từ Parquet. Config
khớp runner.resolve. Tập raw ID tại mỗi K khớp chính xác 492 user eligible
của D04. Nạp checkpoint EASE và dựng lại ranking bằng phép nhân trực tiếp
hàng X với B, lọc candidate, giữ phim có positive train, phá hòa theo ID
rồi nối POP khi cần. Ba user validation chọn theo mục 10 có 1, 103, 1209
positive train và tương ứng 3465/3658, 3340/3533, 2062/2255 ứng viên có
điểm. Top-K và số slot fallback đều khớp wrapper ở cả chín phép so.

Kết quả chỉ áp dụng cho warm cohort với một cấu hình. Chưa kiểm định ý
nghĩa thống kê. Hai run giữ trạng thái preliminary, chưa freeze. Nhóm sẽ
duyệt tuning và test chính thức tại X01. AI hỗ trợ tích hợp, đo và đối
chứng. Reviewer con người cần kiểm tra fixture và bằng chứng khi bàn giao.

## 20. M04-C.2 · Kiểm tra checkpoint trước freeze

C1-01 tái hiện trên fixture khi thay weights.npy bằng nội dung hỏng rồi
tính lại SHA-256, checkpoint_hash và inventory. Trước bản sửa, freeze
vẫn tạo frozen.json. Sau bản sửa, verify_validation và EASE.load dùng
chung read_ease_weights. Hàm mở một ma trận NPY chỉ đọc, tắt pickle,
kiểm tra độ dài file, kiểu float64, kích thước vuông, đường chéo bằng
0 và tính hữu hạn theo từng khối 256 hàng. Loader sao chép ma trận vào
RAM để model hoạt động độc lập với file.

Theo D04, catalog validation trùng mapping item train. Verifier yêu cầu
catalog_size ở mọi K thống nhất và khớp cả ease.json lẫn ma trận.
Verifier chỉ kiểm tra định dạng SHA-256 của input_fingerprint vì không
đọc train. EASE.load kiểm tra fingerprint thực với train. Các kiểm tra
này không chứng minh mọi hệ số ngoài đường chéo đúng với nghiệm đã fit.

16 ca regression trong test_e01_adapters.py tính lại các hash sau khi
thay đổi file hoặc metadata và xác nhận freeze từ chối trước khi ghi
frozen.json. Toàn bộ 417 test đạt trong 22.29 s tại M04-C.2.
AI đã kiểm tra lại hai artifact mục 18 bằng verifier mới,
giữ nguyên source_hash lúc chạy pilot. Cả hai khớp config, macro từ
Parquet và 492 user tại từng K. Đối chứng X @ B ở mục 19 khớp 9/9.
NDCG@10 của EASE và POP lần lượt là 0.136306965 và 0.126123609.
Không chạy lại pilot, không freeze hai run và không dùng tập test.
Reviewer con người cần xác nhận fixture và kết quả đối chứng.

## 21. Bàn giao M04-D.1

TV2 đề nghị review EASE v1 trên `feat/m04-ease`, xuất phát từ main
`86da8b8`. Sau khi đồng bộ PR #8, E01 đăng ký 6/8 adapter, gồm FP-Growth v2 và EASE v1.
E01 kiểm tra checkpoint trước freeze.
M04 dùng nguyên split, candidate, fallback, metric và schema Parquet của D04/E01.

| Nội dung reviewer cần kiểm tra | Bằng chứng | Mục |
|---|---|---|
| Nghiệm theo Steck (2019) | Ví dụ tính tay, đối chứng ridge theo cột, đường chéo bằng 0 và điểm âm | 1, 3, 7, 12, 15 |
| Dữ liệu và scoring | Fit trên positive train, loại toàn bộ phim đã rating, giữ điểm 0 và âm cho phim được hỗ trợ | 4, 6, 14–16 |
| Khả năng chạy ML-1M | Ba lần fit có trung vị 1,708 s, peak RSS lớn nhất 372,32 MiB. Ba lần load cho cùng kết quả chấm điểm với fit | 17 |
| Pilot validation λ = 500 | 492 user, NDCG@10 EASE 0,136307 và POP 0,126124. Đối chứng trực tiếp X @ B khớp 9/9 trường hợp | 18–19 |
| Checkpoint | 16 ca hỏng có checksum và inventory được tính lại đều bị từ chối trước freeze | 20 |

M04-D đã xác minh lại hai run gốc. M04-D.1 chạy 417 test đạt trong
22,23 s. Ruff, kiểm tra diff, lockfile và 62 package đều đạt.
M04-D.1 dùng lại phép đo và source_hash của M04-C ở mục 18. Thời gian
load và RSS mục 17 được đo trước thay đổi loader M04-C.2. Để tái lập,
dùng các lệnh kiểm thử ở mục 14 và lệnh validation ở mục 18. Artifact
và trọng số ở local.

AI hỗ trợ suy dẫn, triển khai, viết test, đối chứng và tổng hợp kết quả.
TV2 đã chốt phạm vi pilot. Các xác nhận sau đang chờ TV1 và TV3 review.

- [ ] Kiểm tra nguồn Steck, phép chuẩn hóa theo cột và fixture tính tay.
- [ ] Kiểm tra cách tách train/validation, fallback và checkpoint trong E01.
- [ ] Đối chiếu số liệu pilot, giới hạn RAM và phạm vi thay đổi với PR #8.

Pilot chỉ xét một cấu hình trên warm cohort ML-1M. Nhóm sẽ duyệt lưới λ,
quy tắc hòa và ngân sách ở X01 trước khi chọn cấu hình, freeze và mở test.
CI và phê duyệt của PM thuộc bước review PR.
