# M03 · FP-Growth và luật kết hợp cho gợi ý phim Top-K

**M03-E.1 · Bàn giao FP-Growth v2, chờ review** · `feat/m03-fpgrowth` ·
model ID `fpgrowth` · mốc tích hợp `86da8b8`.

Mục tiêu là đo xem các phim thường được cùng một người đánh giá tích cực
có giúp xếp hạng phim chưa đánh giá hay không. Cần tách đóng góp của luật
khỏi phần danh sách do Most Popular bổ sung. Mục 1–13 ghi lại thiết kế và
review trước khi code. Mục 14 ghi kết quả M03-B. Mục 15–16 ghi kết quả
M03-C và thay đổi checkpoint v2. Mục 17 ghi baseline, mục 18 so sánh sau tối ưu
và mục 19 ghi quy trình xác minh hai báo cáo. Mục 20 ghi tích hợp E01.
Mục 21 ghi pilot validation trên commit `9a4d484`, chưa freeze.

### Trạng thái hiện hành

Các nhận định về việc còn thiếu trong từng mục phản ánh thời điểm thực hiện mục đó. Dùng bảng này để tra cứu kết quả mới nhất.

| Hạng mục | Trạng thái | Mục |
|---|---|---|
| Thiết kế | Max confidence, hòa giữa phim theo raw ID tăng dần | 1–13 |
| Adapter và checkpoint | V2, đã đối chứng và kiểm tra save/load | 14–16 |
| Tài nguyên | Benchmark train, tối ưu và kiểm tra run2/run3 | 17–19 |
| E01 | Đã đăng ký v2, NoRuleRate riêng trong JSON | 20 |
| ML-1M | Pilot validation so với POP, chưa freeze | 21 |
| Bàn giao | Chờ CI, reviewer độc lập và PM | 22 |
| X01 | Chưa tuning, chưa đánh giá test chính thức | 9, 22 |

## 1. Phạm vi và nguồn quyết định

Theo [D014](../12_decisions.md), M03 thuộc TV2 trong benchmark tám model.
Nhãn M03-A cũ trong [lịch sử UserCF](usercf.md) thuộc M07 của TV1.
Tài liệu này theo trình tự nghiên cứu, kiểm tra dữ liệu, thiết kế, kiểm chứng
và bàn giao của M07. Các quyết định dưới đây chỉ áp dụng cho FP-Growth.

| ID | TV2 chốt | Lý do và hệ quả |
|---|---|---|
| 01 | Tự triển khai FP-Growth trên CPU | Kiểm soát cách đếm, thứ tự và bộ nhớ. Đổi lại phải kiểm chứng cây và phép chiếu độc lập. |
| 02 | Đối chứng bằng ví dụ tính tay, vét cạn và XᵀX int64 | Vét cạn kiểm tra cả bộ ba trên dữ liệu nhỏ. XᵀX kiểm tra toàn bộ cặp trên ML-1M. |
| 03 | Mẫu số là số hàng train, kể cả basket rỗng | Giữ nguyên quần thể train khi đổi ngưỡng. Lọc hàng rỗng sẽ đổi support và lift. |
| 04 | Điểm phim bằng Confidence lớn nhất của luật khớp | Một bằng chứng mạnh đủ tạo điểm. Cộng điểm dễ ưu ái user nhiều lịch sử và đếm lặp các luật phụ thuộc. |
| 05 | Lift chỉ phục vụ phân tích và giải thích | Vẫn giữ luật có Lift ≤ 1 nếu đạt hai ngưỡng. Lọc theo Lift sẽ tạo biến thể khác. |
| 06 | Điểm bằng nhau giữa các phim thì raw movieId tăng dần | Tuân thủ D04. Đề xuất dùng Lift để phá hòa trong [kế hoạch phương pháp](../04_methods.md) không áp dụng cho ranking M03. |
| 07 | Độ dài tối đa 2 hoặc 3, tính cả vế phải | So sánh tác động của việc cho phép hai phim ở vế trái, giới hạn chi phí khai thác. |
| 08 | 12 cấu hình, chọn theo validation NDCG@10 | Pilot là một ô trong lưới. Tách đánh giá cuối khỏi chọn tham số. |

## 2. Cơ sở nghiên cứu và lựa chọn phương pháp

[Agrawal, Imieliński và Swami, 1993](https://research.ibm.com/publications/mining-association-rules-between-sets-of-items-in-large-databases)
đặt bài toán tìm quan hệ giữa các tập sản phẩm trong giao dịch. Ở đây một
giao dịch là **toàn bộ phim có rating train ≥ 4 của một user**. Mỗi phim
xuất hiện tối đa một lần. Hai phim có thể được đánh giá cách nhau nhiều năm.
A → B diễn tả tỷ lệ có B trong nhóm có A, không suy ra thứ tự xem hay nhân quả.

[Han, Pei, Yin và Mao, 2004, R11, tr. 53–87](https://hanj.cs.illinois.edu/pdf/dami04_fptree.pdf)
trình bày cách nén những tiền tố chung và khai thác từng cơ sở dữ liệu điều kiện.
Với mỗi hậu tố, chỉ các tiền tố đi đến nó mới có thể đóng góp cho phần mở rộng
theo thứ tự của cây. Trọng số tại nút hậu tố cho biết chính xác số giao dịch
đi qua tiền tố đó và chứa hậu tố. Đây là phần kế thừa từ bài báo. Cách tạo
basket, giới hạn độ dài, sinh luật một đích, lấy max và fallback là thiết kế dự án.

| Phương án | Giá trị | Giới hạn trong M03 |
|---|---|---|
| Apriori | Dễ kiểm tra từng tầng qua tính chất tập con | Danh sách ứng viên và số lần đếm có thể lớn khi giảm support |
| Ma trận đồng xuất hiện | Đường chéo và hai chiều của một cặp đủ cho luật 1 → 1 | Không xác định được số lần đồng xuất hiện của ba phim từ các biên đôi |
| FP-Growth | Chia sẻ tiền tố, tránh tạo trước mọi bộ ba | Cây có thể nén kém. Chi phí đầu ra vẫn tăng theo số mẫu |
| Trung bình hoặc tổng Confidence | Tận dụng nhiều luật | Trung bình có thể giảm khi thêm một luật yếu. Tổng nhạy với độ dài lịch sử |

**Nguồn triển khai và giấy phép.** Thiết kế dựa trên bài báo, tự viết ở M03-B.
Không dùng mã triển khai FP-Growth bên thứ ba, nên phiên bản và giấy phép
của implementation tham chiếu không áp dụng. Đối chứng dùng phép đếm độc lập
và đại số ma trận với NumPy và SciPy (BSD-3-Clause cho mã chính của mỗi dự án).
Không bổ sung dependency. Xem [nguồn nhóm](../11_references.md) và [lockfile](../../uv.lock).

## 3. Định nghĩa toán học và quy tắc số học

Gọi Bᵤ là basket positive train của hàng u, N là số hàng, n(S) là số hàng
thỏa S ⊆ Bᵤ. Yêu cầu N > 0. Với N dương và mọi basket rỗng, tập luật rỗng hợp lệ.
Đặt s là min_support, c là min_confidence, L là max_len.

- Support của S bằng n(S)/N. S phổ biến khi n(S) ≥ m = ⌈sN⌉.
- Với mỗi tập phổ biến S có 2 ≤ |S| ≤ L, lần lượt lấy từng j ∈ S làm đích.
  Đặt A = S ∖ {j}. Mỗi luật A → j có support bằng support của S.
- Confidence(A → j) = n(S)/n(A). Giữ luật khi n(S) ≥ c · n(A).
- Lift(A → j) = N · n(S)/(n(A) · n({j})). Lift > 1 nghĩa là tỷ lệ có j
  trong nhóm có A cao hơn tỷ lệ toàn train. Lift cao có thể đi cùng mẫu nhỏ.
- Với j thuộc candidate của u, lấy max Confidence trên các luật có A ⊆ Bᵤ
  và đích j. Không có luật thì bỏ khóa j. Không chuẩn hóa trên candidate.

Mọi tập con của S có count ít nhất bằng n(S), vì thế cả hai mẫu số của
luật đều dương và đã có trong bảng count. Thiếu count là lỗi trạng thái.
Chỉ sinh luật sau khi đủ count. Không loại cả nhánh vì một luật trượt Confidence.

Yêu cầu s,c hữu hạn trong (0,1], L nguyên thuộc {2,3}, loại boolean.
Đọc ngưỡng theo giá trị thập phân, chuyển thành phân số p/q. Với support
dùng (pN + q − 1) chia nguyên cho q. Với Confidence so q·n(S) ≥ p·n(A).
Dùng số nguyên đủ rộng khi nhân chéo, kể cả lúc chọn max. Count lưu int64,
chia ra float64 khi trả điểm. Không thêm epsilon hay làm tròn trước ranking.

Nếu nhiều luật cùng điểm cho **cùng phim**, Lift cũng bằng nhau vì chung
mẫu số support(j). Để chọn một lời giải thích ổn định, ưu tiên n(S) lớn hơn,
rồi vế trái ngắn hơn, rồi tuple raw ID tăng dần theo thứ tự từ điển.
Quy tắc này không tác động đến thứ tự giữa các phim.

## 4. Khảo sát TrainBundle MovieLens 1M

Đã đọc lại bằng `load_train_bundle` từ `data/processed/ml1m/<protocol_id>`,
Python 3.12.10, NumPy 2.5.5, SciPy 1.18.1. Chỉ đọc manifest và dữ liệu train.
Theo [D03](../05_data_pipeline.md), hai protocol có mốc thời gian khác nhau.
Không gộp hàng, mapping, count hay checkpoint giữa hai bộ.

| Tên tắt | Protocol | processed_fingerprint |
|---|---|---|
| Chính | warm_topk_v1 | `515f4540dd4f562784b410c8423befa2b8d0a2565d3a4790b35db1795a30cf9c` |
| Dev70 | warm_topk_dev70_v1 | `313dfc44fbd757d900c1692f985f75f613e5a306143615245daf61b4f7ac294c` |

| Train | Users | Phim | Positive nnz | Rỗng | P50 | P90 | P99 | Max | Tổng C(bᵤ,3) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Chính | 5400 | 3662 | 463021 | 4 | 54 | 199 | 447.01 | 1209 | 4732020636 |
| Dev70 | 4870 | 3633 | 407879 | 5 | 52 | 194 | 445 | 1108 | 4084325699 |

### Đối chứng cặp và giới hạn số bộ ba

Hai cột Confidence ghi **số luật 1 → 1 / số phim đích phân biệt**.
U₃ là cận trên của số bộ ba phổ biến phân biệt. Các số dưới đây tính từ
ma trận train, chưa đo số bộ ba thực tế hay chất lượng recommendation.

| Train | s | m | Phim phổ biến | Cặp phổ biến | c = 0.30 | c = 0.50 | U₃ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Chính | 0.05 | 270 | 501 | 7678 | 9931 / 211 | 3615 / 104 | 367480 |
| Chính | 0.02 | 108 | 1088 | 57994 | 48276 / 493 | 13646 / 264 | 7328022 |
| Chính | 0.01 | 54 | 1554 | 170769 | 100758 / 705 | 25131 / 405 | 34705707 |
| Dev70 | 0.05 | 244 | 487 | 7068 | 9218 / 201 | 3270 / 100 | 323892 |
| Dev70 | 0.02 | 98 | 1066 | 53938 | 45365 / 472 | 12764 / 251 | 6609145 |
| Dev70 | 0.01 | 49 | 1529 | 161160 | 95727 / 693 | 23852 / 403 | 31814512 |

### Cách tái lập độc lập với FP-Growth

1. Theo [hướng dẫn bàn giao](../16_data_handover.md), đối chiếu fingerprint.
   Lấy X từ positive CSR nhị phân. Hiệu hai con trỏ hàng liên tiếp cho bᵤ.
   Tính percentile nội suy tuyến tính trên mọi hàng và tổng bᵤ(bᵤ−1)(bᵤ−2)/6.
2. Ép X sang int64 **trước** phép nhân G = XᵀX. Lưu d là bản sao đường chéo
   rồi bỏ đường chéo khi xét cặp. Đếm dᵢ ≥ m và Gᵢⱼ ≥ m với i < j.
3. Xét cả hai hướng của mỗi cặp phổ biến. Giữ i → j nếu 10Gᵢⱼ ≥ 3dᵢ
   hoặc 10Gᵢⱼ ≥ 5dᵢ cho từng cột tương ứng. Đếm riêng số j phân biệt.
4. Với mỗi i, gọi hᵢ là số j > i tạo cặp phổ biến với i theo chỉ số cột.
   U₃ = Σ C(hᵢ,2). Mọi bộ ba phổ biến i < j < k cần cả ij và ik phổ biến.
   Cận này còn tính cả trường hợp jk hoặc ijk trượt support.

Ở s = 0.05 và c = 0.30, luật đôi chỉ có thể đưa tối đa 211 phim khác nhau
vào phần model trên train chính. Số phim thực sự xuất hiện trong Top-K còn
phụ thuộc lịch sử, candidate và cạnh tranh điểm. Không suy ra Coverage@K
hoặc NoRuleRate từ bảng này.

## 5. Kiến trúc dự kiến cho M03-B

### Cây và bảng liên kết

Mỗi nút mang item index, count, tham chiếu cha, ánh xạ con theo item và
liên kết tới nút kế tiếp cùng item. Gốc không đại diện phim. Header Table
lưu tổng count, đầu và cuối chuỗi nút của từng item. Khi thêm đường đi có
trọng số w, tăng count của từng nút trên đường thêm w, chỉ nối header khi
tạo nút mới. Tổng count trên chuỗi phải bằng count item trong cây hiện tại.

Ở mỗi cây, đếm lại tần suất có trọng số, loại item dưới **m toàn cục**,
sắp count giảm rồi raw ID tăng. Dùng cùng thứ tự cho mọi đường trong cây đó.
Đường rỗng không tạo nút. Một basket dài không được cắt bớt theo thời gian
hay popularity. Duyệt đường bằng vòng lặp vì chiều dài có thể vượt 1000.

### Giả mã cho fit

```text
FIT(train, s, c, L)
  Kiểm tra tham số và lấy N, m từ toàn bộ hàng train
  Đọc lại được từng positive_basket với trọng số 1
  Tạo cây gốc qua hai lượt đếm và chèn
  MINE(cây gốc, tập rỗng)
  Với mỗi S đã ghi có ít nhất hai phim
    Với mỗi j thuộc S
      A ← S bỏ j
      Nếu count[S] / count[A] đạt c theo phép nhân chéo
        Ghi vào chỉ mục A luật có đích j, count[S], count[A]
  Sắp ổn định các danh sách theo ID và xác nhận bất biến
  Công bố trạng thái đã fit sau khi hoàn thành mọi kiểm tra

MINE(cây, hậu tố P)
  Duyệt từng x theo thứ tự ngược của header đã sắp
    S ← P hợp {x}
    Ghi count[S] bằng tổng count chuỗi x, khóa chuẩn hóa theo ID
    Nếu kích thước S bằng L thì chuyển sang x kế tiếp
    Với mỗi nút v của x, lấy đường từ gốc tới cha v, bỏ gốc
    Gán cho mỗi đường không rỗng trọng số count[v]
    Dựng cây điều kiện từ các đường trên, vẫn dùng m
    Nếu cây có item thì MINE(cây điều kiện, S)
    Giải phóng cây điều kiện trước khi xét hậu tố tiếp theo
```

**Vì sao đếm đủ và duy nhất.** Mỗi tập có đúng một phim đứng cuối theo
thứ tự của cây hiện hành. Mọi hàng chứa tập này đi qua đúng một nút của
phim cuối và chứa phần còn lại trên đường cha. Chiếu theo count nút giữ
nguyên số hàng đó. Lặp lại lập luận trong cây điều kiện. Nếu item bị loại
vì thiếu m thì mọi tập mở rộng chứa nó cũng thiếu m. Đổi thứ tự cục bộ
sau khi chiếu vẫn giữ tính duy nhất. Gặp lại khóa tập đã ghi là lỗi.
Cây một đường dùng cùng thủ tục để tránh một nhánh tối ưu riêng khó kiểm tra.

### Giả mã cho score

```text
SCORE(raw user, raw candidates)
  Xác minh trạng thái, ánh xạ user và candidate qua mapping của train
  H ← tập đầy đủ các item index trong positive_basket của user
  Với mỗi i trong H
    Xét danh sách luật có vế trái {i} nếu có
    Dù danh sách đơn rỗng, vẫn tra chỉ mục cặp khi L = 3
    Với mỗi j > i có chỉ mục vế trái {i,j} và j thuộc H
      Xét danh sách luật có vế trái {i,j}
  Khi xét một luật, bỏ qua đích ngoài candidates
  Với mỗi đích còn lại giữ luật tốt nhất theo mục 3
  Trả ánh xạ raw movieId sang Confidence float64 cho các đích có luật
```

Chỉ mục đơn và chỉ mục cặp dùng cùng thứ tự ID. Với cặp, chỉ lưu một
chiều theo ID nhỏ hơn và tra membership trong H. Không quét mọi luật
cho từng candidate. Không cắt top luật theo vế trái vì các đích đầu có thể
đã bị loại khỏi candidate. Không tồn tại luật khớp thì trả mapping rỗng.

**M03-A1-01 · Tách hai chỉ mục.** Nếu sau này lọc H để tăng tốc, tập lọc
phải là hợp các thành viên của mọi vế trái, gồm cả hai vị trí trong mỗi cặp.
Ca hồi quy dùng 10 basket gồm 3 ABC, 1 AB, 3 A và 3 B. Với s = 0.30,
c = 0.60, A → C và B → C chỉ đạt 3/7. A → B và B → A cũng trượt ở 4/7.
Do đó A và B đều không là khóa luật đơn. Với hàng AB và candidate C,
L = 3 phải trả C với 3/4 từ AB → C, còn L = 2 trả rỗng.

## 6. Chi phí, phần cứng và điều kiện dừng

Gọi bᵤ là số positive, fᵤ là số phim còn lại sau lọc, T là tổng số nút cây
gốc ngoài root, F là số tập phổ biến và R là số luật qua ngưỡng.

- Hai lượt gốc cần đọc O(Σ bᵤ), sắp O(Σ fᵤ log(1+fᵤ)), chèn trung bình
  O(Σ fᵤ) với bảng băm. T ≤ Σ fᵤ ≤ nnz. Không áp dụng cận T này cho tổng
  mọi cây điều kiện.
- Chi phí khai thác phụ thuộc tổng độ dài các đường chiếu đã duyệt và
  sắp lại trên mọi cây. Duyệt sâu giữ cây tổ tiên và một nhánh điều kiện
  tại một thời điểm. Cần tính thêm bộ đệm đường chiếu, bảng F và chỉ mục R.
  Sinh tối đa 2F₂ + 3F₃ luật trước lọc với Fₖ là số tập độ dài k.
- Score cần tạo tập candidate, duyệt lịch sử, các khóa cặp kề và danh sách
  luật thực sự khớp. Trường hợp xấu có C(|H|,2) cặp và phải đọc tới R luật.
  Bộ nhớ tạm theo candidate, lịch sử và số đích được hỗ trợ.
- Ma trận đối chứng dense int64 chính chiếm 3662² × 8 byte, khoảng 102.3 MiB
  riêng phần tử. Với s = 0.01, cận 3U₃ cho phép tới 104117121 luật từ bộ ba
  trước lọc. Nếu mỗi bản ghi dùng ba ID int32 và hai count int64 đóng gói
  sát nhau, riêng mức cận này tương ứng khoảng 2.72 GiB, chưa có chỉ mục.
  Đây là kịch bản theo cận trên, không phải dự báo RSS.
- CPU thuận tiện cho thao tác con trỏ và nhánh không đều. Chưa có số đo
  biện minh cho GPU. Bắt đầu bằng một tiến trình, đo peak RSS, thời gian
  dựng cây, khai thác, sinh luật, score, lưu và nạp riêng.

Trước pilot, ghi CPU, RAM khả dụng, dung lượng đĩa, giới hạn RSS và thời gian
cho máy chạy trong [experiment note](../14_experiment_template.md). Dùng tiến trình
giám sát để dừng khi vượt ngân sách. Ghi cấu hình, bước dừng, số nút, số tập
và số luật đã xử lý. Không dùng checkpoint dở, không tự tăng s hay c, không
điền điểm cho trial lỗi. Nếu cần đổi lưới, trình nhóm trước khi chạy lại.
Ngưỡng tài nguyên cụ thể phụ thuộc máy chạy M03-D.

**M03-A1-05 · Theo dõi bộ nhớ theo giai đoạn.** Giá trị 2.72 GiB chỉ mô tả
phần dữ liệu đóng gói tại cận đã nêu. Không dùng giá trị đó làm giới hạn RSS.

| Giai đoạn | Trạng thái cùng tồn tại | Bằng chứng cần ghi |
|---|---|---|
| Mining | Train, cây gốc, header, cây con trên nhánh hiện tại, đường chiếu và bảng count | Số nút, độ sâu, số tập theo độ dài, peak RSS |
| Sinh luật | Bảng count còn cần tra, chỉ mục đơn và cặp đang tạo | Số luật trước và sau lọc, peak RSS khi hai bảng cùng tồn tại |
| Score | Train, chỉ mục, tập H, candidate và luật tốt nhất từng đích | Số khóa cặp đã duyệt, số luật khớp, RSS và thời gian theo độ dài lịch sử |
| Save/load | Trạng thái model, mảng chuyển đổi, bộ đệm NPZ và chỉ mục dựng lại | Peak RSS riêng cho lưu và nạp, kích thước file |

Tính cả chi phí object Python, dictionary, tuple và liên kết cha/con. Tránh
giữ danh sách mọi cây con. Bỏ tham chiếu cây sau mining và bảng count dư
sau sinh luật. Chu trình tham chiếu có thể trì hoãn thu hồi bộ nhớ. Đo RSS
từ tiến trình giám sát, ghi khoảng lấy mẫu và RSS nền sau nạp train.
Khi tra cặp theo danh sách kề, chi phí gồm cả các j không thuộc H.
C(|H|,2) chỉ chặn số cặp khớp, không chặn tổng số khóa kề phải duyệt.
Chỉ mở rộng sang L = 3 sau khi ghi nhận pilot trong ngân sách. Đo lần lượt
từ s lớn đến nhỏ và dừng theo quy tắc trên nếu chạm giới hạn.

## 7. Ví dụ tính tay và kết quả kỳ vọng

Quy ước A < B < C < D < E theo raw ID. Dùng s = 0.30, c = 0.60, L = 3.
Các hàng giống nhau thuộc những user khác nhau.

| Hàng | Basket | Hàng | Basket |
|---|---|---|---|
| 1 | ABC | 6 | ABD |
| 2 | ABC | 7 | ABCD |
| 3 | AB | 8 | AD |
| 4 | AC | 9 | CE |
| 5 | BC | 10 | ∅ |

N = 10, m = 3. A có 7, B và C mỗi phim 6, D có 3, E có 1.
Sau khi loại E, hàng 9 vẫn đóng góp cho C.

```text
root
├─ A 7
│  ├─ B 5
│  │  ├─ C 3
│  │  │  └─ D 1
│  │  └─ D 1
│  ├─ C 1
│  └─ D 1
├─ B 1
│  └─ C 1
└─ C 1
```

Header C có tổng 3 + 1 + 1 + 1 = 6. Các tiền tố khác rỗng của C là
AB trọng số 3, A trọng số 1 và B trọng số 1. Suy ra AC = 4, BC = 4,
ABC = 3. Với D có ABC, AB và A cùng trọng số 1. Chỉ A đạt 3 nên có AD,
không có ABD dù B xuất hiện trong hai trên ba đường của D.
Bổ sung AB = 5 được 4 tập đơn, 4 cặp, 1 bộ ba.

| Tập | Luật và Confidence | Luật giữ |
|---|---|---|
| AB | A → B 5/7, B → A 5/6 | Cả hai |
| AC | A → C 4/7, C → A 4/6 | C → A |
| AD | A → D 3/7, D → A 3/3 | D → A |
| BC | B → C 4/6, C → B 4/6 | Cả hai |
| ABC | AB → C 3/5, AC → B 3/4, BC → A 3/4 | Cả ba |

Kỳ vọng 11 luật trước lọc và 9 sau lọc. AB → C có support 0.30,
Confidence 0.60 và Lift 1. Luật đạt đúng hai ngưỡng vẫn được giữ.
Nếu bỏ hàng rỗng, Lift này thành 0.9, cho thấy cần kiểm tra cả mẫu số.

- Hàng 3 với candidate C,D,E chỉ hỗ trợ C. B → C đạt 4/6 vượt
  AB → C đạt 3/5. Với K = 2, D04 bổ sung D trước E theo count train.
- Hàng 4 với candidate B,D,E cho điểm B bằng 3/4 nhờ AC → B,
  cao hơn 5/7 và 4/6. Khi L = 2 điểm B giảm còn 5/7.
- Hàng 9 với candidate A,B,D cho A và B cùng 4/6. A đứng trước B
  dù Lift của C → A nhỏ hơn Lift của C → B. Đây là ca hồi quy cho D04.
- Hàng 10 trả mapping rỗng khi gọi trực tiếp. Hàng này không thuộc cohort warm.

## 8. Tương thích D04 và E01

Theo [Shared Data Contract](../15_shared_data_contract.md) và [E01](e01.md),
adapter chịu trách nhiệm học luật và trả điểm. Các bước dưới đây là yêu cầu
cho phiên bản đầu tiên, chưa đăng ký vào runner.

| Giao diện | Trách nhiệm và kiểm tra |
|---|---|
| `fit(train: TrainBundle) -> None` | Chỉ đọc positive_basket theo internal index. Giữ mapping và metadata tương ứng. Không sửa CSR đầu vào hoặc đọc partition khác. |
| `score(user_id, candidate_ids)` | Nhận raw ID, trả subset mapping raw ID → số hữu hạn. Candidate rỗng trả mapping rỗng. Báo lỗi nếu chưa fit hoặc ID lạ. |
| `capabilities` | `ModelCapabilities(False)`. Item zero-positive không thể có luật đạt support dương. |
| `save(directory)` | Thư mục mới, rỗng. Ghi sidecar D04 qua ModelArtifactMetadata.from_train và lưu model_metadata.json. Không ghi đè. |
| `load(directory, train)` | Gọi ModelArtifactMetadata.load_for_train với ID và version trước khi đọc state. Bất kỳ lệch metadata nào đều dừng. |

Đề xuất version `1`. Lưu JSON mô tả phiên bản, ngưỡng, L, số hàng, kích thước
và checksum của NPZ. NPZ chỉ chứa mảng số cho count đơn và các bảng luật
theo độ dài vế trái, mỗi dòng có ID, count hợp và count vế trái. Nạp với
pickle tắt. Kiểm tra checksum, dtype, shape, miền chỉ số, tính duy nhất,
đích ngoài vế trái, count hợp dương không vượt count hai vế, ngưỡng và thứ
tự chuẩn. Dựng lại chỉ mục từ bảng và lấy lịch sử từ train tương thích.
Không cần lưu cây hay bản sao lịch sử. Checksum hỗ trợ phát hiện hỏng file,
không thay thế kiểm tra fingerprint hoặc nguồn gốc artifact.

### M03-A1-04 · Bất biến của checkpoint và vòng đời model

1. Lưu vector count đơn đủ mọi cột theo mapping, kể cả count 0. Khi nạp,
   đối chiếu chính xác với `train.popularity`, N với số hàng, phiên bản và
   bộ (s,c,L) với cấu hình đã lưu. Runner đối chiếu thêm với cấu hình run
   khi tích hợp. D04 sidecar chỉ xác nhận danh tính model và dữ liệu.
2. Ghi rõ ID trong NPZ là internal index. Vế trái sắp tăng nghiêm ngặt.
   Mỗi khóa (A,j) duy nhất. Với L = 2 bảng luật hai tiền đề phải rỗng.
   Kiểm tra lại m và Confidence bằng số nguyên từ tham số đã nạp.
3. Mọi lần gặp cùng tập, dù ở vế trái hay tập hợp hai vế, phải cho cùng
   count. Ví dụ AB → C và AC → B phải có cùng n(ABC). Đối chiếu count
   tiền đề đơn với vector singleton. Không đòi mọi hướng luật cùng tồn tại
   vì từng hướng có thể trượt Confidence. Các bất biến này không chứng minh
   bảng luật đầy đủ, việc đó thuộc đối chứng M03-C.
4. Ghi state và checksum vào thư mục mới, ghi sidecar cuối cùng. Chỉ nhận
   checkpoint đủ file và qua mọi kiểm tra. Thư mục dở phải bị từ chối,
   lần ghi sau dùng thư mục mới. Thử sửa count rồi tính lại checksum để
   xác minh kiểm tra ngữ nghĩa hoạt động độc lập với kiểm tra file.
5. Fit xây trạng thái riêng đến khi kiểm tra xong mới thay thế trạng thái
   đang dùng. Lỗi lần đầu giữ model chưa fit. Refit lỗi giữ nguyên toàn bộ
   bản tốt trước đó, gồm metadata và điểm. Không tiếp tục run bị lỗi.

### M03-A1-06 · Ranh giới raw ID khi gọi score trực tiếp

| Đầu vào | Hành vi dự kiến |
|---|---|
| Chưa fit hoặc chưa load thành công | Báo `ContractError` trước khi tra mapping |
| Số nguyên Python hoặc NumPy trong miền ID | Chấp nhận, chuẩn hóa thành int |
| Boolean, số thực, chuỗi, kể cả nằm lẫn trong dãy số nguyên | Báo `TypeError` trước khi ép kiểu cả dãy |
| User hoặc candidate lạ | Báo `UnknownEntityError`, không dùng sentinel −1 để index |
| User hợp lệ, candidate rỗng | Trả mapping rỗng |
| User biết nhưng không có positive, candidate hợp lệ | Trả mapping rỗng |
| Candidate hợp lệ bị lặp | Chỉ chấm một lần cho mỗi ID, kết quả không phụ thuộc thứ tự |

Kiểm tra user trước khi trả sớm cho candidate rỗng. Kiểm tra toàn bộ
candidate trước khi trả sớm cho lịch sử rỗng. Đây là lựa chọn của adapter
M03 cho lời gọi trực tiếp. Wrapper chung vẫn áp dụng điều kiện eligible.

D04 loại mọi rating đã quan sát kể cả rating thấp khi xây candidate.
Model không cộng điểm popularity, tự lọc seen hoặc tự chèn fallback.
D04 xếp điểm giảm, raw ID tăng rồi nối phần thiếu bằng positive count giảm
và raw ID tăng, kể cả phim count 0. Không lặp phim. Khi thiếu candidate
thì trả danh sách ngắn. E01 chấm toàn bộ candidate một lần mỗi user và
lấy K = 5, 10, 20 trên cùng cohort.

### Phân biệt ba đại lượng

Gọi U là tập user thực sự được đánh giá, aᵤ là số candidate có điểm trước
fallback, fᵤₖ là số phim fallback, rᵤₖ là độ dài danh sách trả về.

- Raw NoRuleRate = số u có aᵤ = 0 chia |U|. Tính sau lọc candidate,
  trước cắt K. Luật chỉ trúng phim đã thấy vẫn tính là không có đích hợp lệ.
- User fallback rate@K = số u có fᵤₖ > 0 chia |U|.
- Tỷ trọng vị trí fallback@K = Σ fᵤₖ / Σ rᵤₖ. Đây là chẩn đoán bổ sung
  của M03, tính trên số vị trí thực trả.

Mẫu số 0 trả None. Ở hàng 3 của ví dụ, K = 2 cho aᵤ = 1, fᵤₖ = 1,
rᵤₖ = 2. User này cần fallback nhưng không thuộc nhóm no-rule.
Báo cáo thêm Coverage@K trước và sau fallback, tỷ lệ candidate có điểm,
số user, số luật từng độ dài, số đích phân biệt. Giữ dữ liệu từng user
ở máy local. Không tự đổi schema metric chung để thêm chẩn đoán.

**M03-A1-02 · Điểm thu thập NoRuleRate tại M03-D.** Ở mốc đối chiếu,
[evaluator](../../src/movie_rec/evaluation/evaluator.py) tạo một
`RecommendationResult` mỗi user tại max K. [Aggregation](../../src/movie_rec/evaluation/aggregation.py)
chỉ trả metric từng user cùng thống kê tổng hợp. Hai dãy supported count
(0,10) và (5,5) đều có tổng 10 nhưng NoRuleRate lần lượt là 1/2 và 0.

Đếm số result có `supported_candidate_count == 0` trên danh sách gốc trước
khi tách các K. Đối chiếu đúng tập user eligible, không trùng ID, ghi tử số,
mẫu số và tỷ lệ một lần cho mỗi run. Không gọi score lần hai. Không suy từ
số slot fallback hoặc số user thiếu K. M03-D cần thống nhất với người phụ
trách E01 cách xuất diagnostic trước khi thay đổi giao diện chung. Nghiệm thu
bằng hai dãy trên và kiểm tra tỷ lệ bất biến ở K = 5, 10, 20.

## 9. Pilot và kế hoạch validation

Lưới cho `warm_topk_v1` là tích Descartes của ba trục.

| Tham số | Giá trị | Ý nghĩa khi so sánh |
|---|---|---|
| min_support | 0.05, 0.02, 0.01 | Mức mở rộng tập phim và chi phí |
| min_confidence | 0.30, 0.50 | Đánh đổi giữa số luật và độ mạnh có điều kiện |
| max_len | 2, 3 | Giá trị tăng thêm của luật có hai phim ở vế trái |

Bắt đầu ở (0.05, 0.30, 2). [Config](../../configs/models/fpgrowth.json)
tại M03-A ghi proposed_pilot_defaults (0.02, 0.30, 3), một ô khác trong lưới.
M03-B cần truyền tham số tường minh và kiểm tra config hiệu lực trước pilot.
Không thay config trong M03-A. Mốc kiểm tra đầu tiên là 7678 cặp, 9931 luật,
211 đích trên train chính. **Chưa có kết quả chạy model.**

**M03-A1-03 · Nguồn tham số thực thi.** [Runner](../../src/movie_rec/experiments/runner.py)
truyền trực tiếp params trong JSON vào constructor. M03-B cần đồng bộ
default constructor và JSON về (0.05, 0.30, 2). Kiểm tra khởi tạo mặc định,
khởi tạo từ JSON và truyền bộ khác tường minh, ví dụ (0.02, 0.30, 3).
Trường hợp cuối phải giữ nguyên override. M03-D đối chiếu tham số thực dùng
với config run, checkpoint sau load và định danh thí nghiệm trước khi nhận
kết quả. Khi đăng ký adapter, cập nhật cả kiểm tra registry trong
[test E01](../../tests/integration/test_e01_adapters.py) và giữ các adapter cũ.

Chạy mỗi cấu hình xác định một lần theo [protocol](../06_evaluation.md).
Thử L = 2 trước, sau đó L = 3 theo s giảm dần. Với cùng s,L, có thể dùng
lại count bất biến nếu chứng minh tương đương và ghi rõ chi phí dùng chung.
Mỗi bộ tham số vẫn tính một trial. Dev70 chỉ kiểm tra độ nhạy theo kế hoạch
nhóm, không chọn lại tham số. Chọn validation NDCG@10 lớn nhất chưa làm tròn.

**M03-A1-08 · Chọn cấu hình cuối.** Pilot chỉ kiểm tra khả năng chạy và
tính đúng. Nếu validation NDCG@10 bằng nhau tuyệt đối, TV2 đề xuất ưu tiên
L nhỏ hơn, s lớn hơn rồi c lớn hơn để giảm số luật. Ghi quy tắc nhóm xác nhận
vào kế hoạch trước khi tuning. Chưa coi đề xuất này là quyết định chung.
Quy tắc hòa giữa các phim vẫn là raw movieId tăng dần trong mọi trial.

Ghi đủ Precision, Recall, NDCG, Coverage, Novelty theo E01, chi phí và
chẩn đoán mục 8. Đối chiếu với POP cùng cohort để tránh quy kết điểm do
fallback cho luật. Không chọn mô hình từ điểm test. Không refit trên
validation. Test chỉ thuộc đợt đánh giá cuối sau khi nhóm khóa cấu hình.

## 10. Kế hoạch kiểm chứng và tiêu chí nghiệm thu

| Giai đoạn | Ca kiểm tra | Điều kiện đạt |
|---|---|---|
| B · xây cây | Hàng trùng giữa user, đường rỗng, cây một nhánh, tiền tố có trọng số, item đồng count | Khớp cây mục 7, tổng header đúng, không mất trọng số, thứ tự ổn định |
| B · ngưỡng | Count ngay dưới, bằng và trên m, sN không nguyên, c = 1, s = 1, NaN, boolean, L sai | So chính xác ở biên, từ chối cấu hình sai |
| B · luật | L = 2 và 3 trên ví dụ | L = 2 có 8 tập và 6 luật giữ. L = 3 có 9 tập và 9 luật giữ. Không có đích lặp trong vế trái |
| B · score | Hàng 3, 4, 9, 10, raw ID thưa, đảo candidate, không có luật, mọi đích đã seen | Đúng tập khóa và max, không thêm điểm 0. Hòa theo raw ID tại D04 |
| C · đối chứng nhỏ | Liệt kê mọi tập tới L trên tập phim nhỏ, đếm bằng kiểm tra tập con trực tiếp, sinh luật và quét tuyến tính | So từng khóa, count, luật và điểm với adapter. Không dùng chung hàm đếm, sinh luật hoặc chỉ mục |
| C · biến đổi | Đảo thứ tự hàng kèm mapping, nhân đôi toàn bộ giao dịch, hạ s hoặc c | Đảo hàng giữ luật. Nhân đôi tăng gấp đôi count, giữ tỷ lệ. Hạ ngưỡng không làm mất luật cũ |
| C · ML-1M | Đối chiếu từng singleton, cặp và hướng luật với XᵀX. Với bộ ba, chọn mẫu cố định cùng các ca sát m và giao ba tập user | Khớp count nguyên và điều kiện giữ. Không suy rộng từ mẫu thành kiểm tra toàn bộ bộ ba |
| C · số học | So với phân số chính xác, gồm luật đồng điểm và phim có Lift khác nhau | Count, membership và thứ hạng khớp tuyệt đối. Sai số tuyệt đối điểm ≤ 1e−12 |
| D · lưu và nạp | Round-trip, nhầm protocol, sai fingerprint, version, NPZ hỏng hoặc trùng luật | Điểm và danh sách giữ nguyên sau nạp đúng. File sai bị từ chối trước scoring |
| D · tích hợp | Kiểm tra registry và test adapter E01, giữ nguyên các model cũ, K lớn hơn số ứng viên, thiếu score một phần và toàn bộ | Đúng cohort, không leakage, không duplicate, chẩn đoán khớp tính tay |
| D · tài nguyên | Basket dài, nhiều nhánh, chạy lặp, lỗi giữa fit | Không tràn ngăn xếp theo độ dài basket, không dùng trạng thái dở, báo chi phí thực |
| E · bàn giao | Chạy lại pytest, Ruff, kiểm tra lock và diff, rà soát báo cáo và CI | Ghi lệnh, phiên bản, fingerprint, kết quả thật và giới hạn. Reviewer độc lập kiểm tra trước khi PM duyệt |

## 11. Rủi ro và quyết định chuyển giai đoạn

- **Thiên lệch phổ biến.** Confidence cao có thể do đích quá phổ biến.
  Đọc Lift, Coverage và Novelty cùng POP. Không đổi công thức sau khi thấy điểm.
- **Lịch sử dài.** Mỗi user chỉ đóng góp một lần cho mỗi tập, nhưng user
  hoạt động nhiều đóng góp cho nhiều tập hơn. Không lấy mẫu bớt basket.
- **Phim hiếm và user ít positive.** Ngưỡng support có thể giới hạn mạnh
  phạm vi gợi ý. Không loại user không có luật khỏi đánh giá.
- **Giới hạn diễn giải.** Dữ liệu rating có chọn lọc, cohort warm không đại diện
  user mới. Kết quả ML-1M không tự động áp dụng cho ML-20M.

**Bằng chứng M03-A.** TV2 chốt các lựa chọn 01–08. AI hỗ trợ tổng hợp nguồn,
phân tích D04, tính thống kê tổng hợp trên hai TrainBundle và đối chiếu ví dụ
bằng vét cạn độc lập. Đã xác nhận 9 tập phổ biến và 9 luật đạt ngưỡng ở L = 3.
Chưa có kiểm thử adapter. Việc kiểm tra độc lập của con người vẫn cần ghi
trong note hoặc PR, gồm phép chiếu có trọng số, mẫu số, các ca hòa và khả năng
tái lập bảng train. Không ghi nhận thay reviewer.

## 12. M03-A.1 · Bằng chứng kiểm chứng độc lập

Lần rà soát chỉ đọc tại `44268b8` đối chiếu kế hoạch gốc `6dd28b1`,
D04 `cac5568`, M07 `0c19773` và E01 `44268b8`. M03 vẫn thuộc TV2 theo
[roadmap](../08_roles_and_roadmap.md). D014 không chuyển FP-Growth sang M07.

### Đối chứng bằng giao tập user

M03-A dùng XᵀX. M03-A.1 đọc lại hai TrainBundle bằng cùng loader, đối chiếu
cả hai fingerprint đầy đủ ở mục 4 rồi thực hiện cách đếm khác trên CPU.
Hai phép đo dùng chung nguồn dữ liệu, nên chỉ kiểm tra độc lập cách đếm,
không kiểm định lại logic chia tập D03.

1. Đi qua từng hàng bằng `positive_basket`. Ghi kích thước kể cả hàng rỗng.
   Với mỗi phim i, đặt bit u trong bitset Uᵢ khi hàng u chứa i.
2. Đếm số bit bật của Uᵢ để lấy n(i). Chỉ ghép hai phim đủ m, mỗi cặp
   i < j một lần. Đếm bit bật của giao Uᵢ ∩ Uⱼ để lấy n(ij).
3. Với cặp đạt m, tăng hᵢ. Kiểm tra riêng từng hướng bằng nhân chéo với
   count tiền đề tương ứng. Đếm luật và đích phân biệt, cộng C(hᵢ,2) như mục 4.

| Train | m | Phim / cặp | Luật / đích ở 0.30 | Luật / đích ở 0.50 | Cận U₃ |
|---|---:|---:|---:|---:|---:|
| Chính | 270 | 501 / 7678 | 9931 / 211 | 3615 / 104 | 367480 |
| Chính | 108 | 1088 / 57994 | 48276 / 493 | 13646 / 264 | 7328022 |
| Chính | 54 | 1554 / 170769 | 100758 / 705 | 25131 / 405 | 34705707 |
| Dev70 | 244 | 487 / 7068 | 9218 / 201 | 3270 / 100 | 323892 |
| Dev70 | 98 | 1066 / 53938 | 45365 / 472 | 12764 / 251 | 6609145 |
| Dev70 | 49 | 1529 / 161160 | 95727 / 693 | 23852 / 403 | 31814512 |

Cả sáu dòng khớp các tổng ở mục 4. Hai bộ cũng khớp kích thước, nnz,
số basket rỗng, P50/P90/P99/max và tổng số lượt chọn ba phim trong từng
basket. Chưa so từng khóa giữa hai phương pháp trên ML-1M. U₃ vẫn là
cận trên. Chưa đo số bộ ba phổ biến thực tế, thời gian model hay chất lượng
xếp hạng. Lần kiểm tra này không đọc nhãn validation hoặc test.

Ví dụ mục 7 đã được vét cạn trực tiếp trên 10 basket trong M03-A và soát
lại ở A.1. Bốn tập đơn, bốn cặp và một bộ ba cho 8 + 3 hướng luật.
Loại A → C và A → D còn 9 luật. Khi L = 2 bỏ ba hướng của ABC còn 6.
Đây là bằng chứng tính toán do AI hỗ trợ. Chưa có xác nhận của reviewer
con người hoặc kết quả chạy implementation.

## 13. M03-A.2 · Tiêu chí nghiệm thu sau review

### M03-A1-07 · Các ca hồi quy bắt buộc bổ sung cho M03-B

Các ca sau bổ sung cho mục 10. Chúng mô tả kết quả kỳ vọng trước khi viết
test. Không đánh dấu đạt khi chưa chạy trên adapter.

| Ca | Dữ liệu hoặc thao tác | Kết quả cần đạt |
|---|---|---|
| Chỉ có luật cặp cho đích | 10 basket tại mục 5, đảo thứ tự candidate và lặp ID | C đạt 3/4 khi L = 3, mất hỗ trợ khi L = 2 |
| Trọng số và ngưỡng toàn cục | Dùng nhánh C và D mục 7 | AB trong phép chiếu C có trọng số 3, ABC = 3. ABD = 2 không được giữ |
| Đảo thứ tự cục bộ | 3 ABC, 1 BC, 2 A, s = 0.50 | Gốc A = 5 trước B = 4 và C = 4. Chiếu C có B = 4 trước A = 3. ABC xuất hiện đúng một lần với count 3 |
| Đường dài | Một basket 1209 phim, đặt L = 2, s = 1 | Duyệt đường không tràn ngăn xếp. Kiểm tra dựng và chiếu riêng để tránh sinh mọi luật trong unit test |
| Mọi hàng rỗng | N dương, chỉ có rating dưới 4 | Không có luật, score rỗng, save/load giữ kết quả |
| Basket trùng và ngưỡng đúng biên | Hàng 1, 2 và 7 của ví dụ mục 7 cùng chứa ABC | Đếm đủ ba user, AB → C đạt đúng s và c |
| ID và zero-positive | ID thưa, ID lạ ở cuối dãy, boolean, user rỗng, phim chỉ có rating thấp | Khớp bảng mục 8, không đọc nhầm hàng cuối, không trả khóa cho phim thiếu tín hiệu |
| Checkpoint hỏng | Lệch fingerprint, thiếu file, count xung đột, luật cặp ở L = 2 | Từ chối trước score, kể cả state sai ngữ nghĩa có checksum hợp lệ |
| Refit lỗi | Gây lỗi giữa fit lần đầu và khi đã có bản tốt | Lần đầu chưa fit. Lần sau điểm, metadata và cấu hình cũ còn nguyên |

### Điều kiện chuyển giai đoạn

| Phát hiện | Quyết định đã ghi | Bằng chứng phải có để nghiệm thu |
|---|---|---|
| M03-A1-01 | H đầy đủ và hai chỉ mục độc lập, mục 5 | B · ca chỉ có luật cặp đạt |
| M03-A1-02 | Đếm user trước aggregation, mục 8 | D · thống nhất đầu ra với E01, phân biệt 1/2 và 0 trên hai dãy đối chứng |
| M03-A1-03 | Đồng bộ nguồn tham số, mục 9 | B · constructor và JSON khớp, override có hiệu lực. D · runner và checkpoint khớp |
| M03-A1-04 | Bất biến state, mục 8 | B · round-trip, lỗi ghi dở và refit. C · kiểm tra độc lập state sai |
| M03-A1-05 | Đo bộ nhớ từng giai đoạn, mục 6 | D · ghi ngân sách trước pilot, lưu số đo và lý do dừng nếu có |
| M03-A1-06 | Hành vi raw ID, mục 8 | B · từng dòng của bảng ID có test |
| M03-A1-07 | Ma trận kiểm thử mục 10 và 13 | B · test hồi quy đạt. C · đối chứng độc lập theo từng khóa và điểm |
| M03-A1-08 | Tách pilot và lựa chọn cuối, mục 9 | D · ghi nhận quy tắc hòa được nhóm xác nhận trước tuning |

**Kết luận A.2.** Giữ nguyên tám quyết định của TV2 ở mục 1. Cả tám phát hiện
đã có phương án xử lý ở mức thiết kế. TV2 có thể bắt đầu M03-B khi cho phép
triển khai. Việc thống nhất đầu ra NoRuleRate, ngân sách máy và quy tắc hòa
giữa cấu hình thuộc M03-D. M03-E cập nhật bằng chứng thực thi và ghi nhận
review của con người. A.2 chỉ cập nhật tài liệu, chưa thay đổi mã hay config.

## 14. M03-B · Triển khai và kiểm chứng cục bộ

[FPGrowth](../../src/movie_rec/models/fpgrowth.py) phiên bản 1 và JSON đã
đồng bộ ở s = 0.05, c = 0.30, L = 2. Constructor nhận ba tham số ở mục 9.
Sau fit hoặc load, `params`, `rule_count` và `model_metadata` cung cấp cấu
hình, tổng số luật và định danh D04. `score` trả điểm theo raw ID.

Hai chi tiết triển khai khác cách biểu diễn ban đầu ở mục 5 và 6.
Header giữ danh sách nút theo item. Bảng tra con theo (cha, item) chỉ tồn tại
trong lúc chèn, sau đó chỉ giữ đường cha để chiếu. Mỗi hàng luật trong NPZ
dùng int64 cho cả ID và count, nên một hàng hai tiền đề chiếm 40 byte.
Ước lượng 28 byte mục 6 chỉ áp dụng cho phương án ID int32.

Checkpoint gồm `rules.npz`, `fpgrowth.json` và `model_metadata.json`.
JSON lưu thêm tổng số luật để phát hiện mất dòng ngay cả khi checksum NPZ
đã được tính lại. Cần cung cấp TrainBundle tương thích khi load.

### Bằng chứng thực thi

- [51 test FP-Growth](../../tests/unit/test_fpgrowth.py) gồm ví dụ tính tay,
  vét cạn trên các basket cố định và 8 seed từ 0 đến 7, D04 ranking/fallback,
  kiểm tra refit và checkpoint. Suite toàn repo đạt 402 test trong 26.94 giây.
  Ruff, kiểm tra lockfile và diff đều đạt. Pytest dùng basetemp riêng và
  cache dưới artifacts trên Windows.
- Trên hai fingerprint mục 4, fit riêng từng TrainBundle với default M03-B.
  Ép X sang int64 trước XᵀX. Với mỗi ô ngoài đường chéo đạt m và
  10Gᵢⱼ ≥ 3Gᵢᵢ, đối chiếu khóa (i,j) và cặp (Gᵢⱼ,Gᵢᵢ) với bảng luật đã
  fit. Cả hai bộ khớp toàn bộ khóa và count. Số cặp phổ biến dưới đây
  lấy từ tam giác trên của ma trận đối chứng.

| Train | Cặp phổ biến đối chứng | Luật adapter | Đích | Luật khác đối chứng |
|---|---:|---:|---:|---:|
| Chính | 7678 | 9931 | 211 | 0 |
| Dev70 | 7068 | 9218 | 201 | 0 |

AI hỗ trợ triển khai và chạy kiểm tra. Chờ reviewer con người xác nhận
thuật toán, ca kiểm thử và bằng chứng. Chưa kiểm chứng bộ ba trên ML-1M,
chưa đo peak RSS, đăng ký runner, bổ sung NoRuleRate hay tuning.
Đối chứng train-only này không sử dụng validation hoặc test ML-1M.

## 15. M03-C · Kiểm chứng độc lập và các lỗi tái hiện trên v1

M03-C đối chiếu kết quả khai thác bằng giao tập user, độc lập với FP-Tree.
Ở s = 0.05, c = 0.30, kết quả trên đầu vào hợp lệ khớp bảng mục 16.
Quá trình thử thay đổi dữ liệu sau fit và thử checkpoint bất thường phát
hiện bốn lỗi dưới đây. Các ví dụ dùng basket mục 7, A–E có raw ID lần lượt
101, 205, 308, 407, 509. Phim 612 không có positive.

| ID | Mức độ | Hiện tượng v1 | Sửa trong C.1 và kết quả mong đợi |
|---|---|---|---|
| M03-C-01 | Cao | Hoán đổi C và D giữa AC và ABD trong CSR bên ngoài sau fit làm điểm B của user 40 đổi từ 3/4 xuống 5/7 | Sao chép mapping và CSR, tự tính popularity, giữ các mảng chỉ đọc. Sau fit hoặc load điểm vẫn 3/4, kể cả sau lưu lại |
| M03-C-02 | Cao | Loader chấp nhận raw ID dịch 1000 đơn vị hoặc lịch sử thay đổi giữ nguyên tổng từng cột và metadata | Đối chiếu fingerprint thực của mapping và CSR trước khi đọc NPZ. Dữ liệu khác bị từ chối |
| M03-C-03 | Cao | Sửa cả hai hướng AB từ 5 lên 6 ở L = 2 rồi cập nhật checksum làm điểm B tăng từ 5/7 lên 6/7 | Tính lại count từ lịch sử cho từng tập xuất hiện trong checkpoint. Từ chối sai lệch ở count hợp hoặc tiền đề |
| M03-C-04 | Trung bình | Fit chấp nhận CSR có giá trị 0 được lưu, chỉ số âm, cột lặp hoặc activity sai | Kiểm tra trước fit và load. Refit lỗi vẫn giữ nguyên bản tốt |

### Quy trình tái lập đối chứng train-only

1. Nạp riêng từng TrainBundle ở mục 4. Từ các tọa độ khác 0 của positive
   tạo bitset user cho mỗi phim. Tính count đơn và cặp theo mục 12.
2. Với từng i, ghép các cặp ij và ik phổ biến có i < j < k. Khi jk cũng
   phổ biến, đếm bit bật trong giao ba tập user. Giữ nếu đạt m. Mọi bộ ba
   đủ support đều có ba cặp phổ biến nên cách duyệt này bao phủ đầy đủ.
3. Cho L lần lượt bằng 2 và 3. Với từng tập S dài 2 đến L và từng đích j,
   kiểm tra 10n(S) ≥ 3n(S ∖ {j}). So toàn bộ ánh xạ (vế trái, đích) tới
   (count hợp, count tiền đề) với các hàng luật đã fit. So cả hai chiều
   để phát hiện luật thừa và thiếu.
4. Mỗi protocol khởi tạo lại NumPy default_rng(42), lấy 32 hàng khác nhau
   không rỗng từ danh sách chỉ số tăng dần, không hoàn lại. Lấy mọi phim
   train trừ các phim có rating train bất kỳ của hàng. Quét toàn bộ luật
   đối chứng, lấy max theo đích, so chính xác cả khóa và điểm với adapter.
5. Save vào thư mục tạm, load với train tương ứng. So lại mapping điểm
   khi đảo candidate trên cả bản fit và bản load. Xóa checkpoint tạm sau
   khi hoàn thành. Không dùng cohort hay nhãn held-out cho phép thử này.

## 16. M03-C.1 · Trạng thái sau sửa

### Dữ liệu đầu vào và checkpoint

Adapter dùng chung bước kiểm tra và sao chép ở fit và load. CSR phải đúng
shape, uint8, chỉ chứa 1, indptr hợp lệ, chỉ số trong miền, tăng nghiêm
ngặt từng hàng. Tạo lại CSR để tránh tin vào cờ canonical đã cache. Kiểm
tra cả user_positive_count và item_positive_count int64 từ ma trận thực.
State chỉ giữ bản sao dữ liệu cần thiết cùng metadata và chỉ mục luật.

**Checkpoint v2 yêu cầu fit và save lại nếu còn artifact M03-B v1.**
Khi tích hợp E01 ở M03-D, dùng model ID `fpgrowth` và version `"2"`.
Giữ nguyên sidecar D04 và kiểm tra checksum. Sau kiểm tra sidecar, kiểm
tra snapshot rồi so `input_fingerprint` trong `fpgrowth.json` trước khi
đọc `rules.npz`. Dùng array_fingerprint của dự án trên hai trục raw ID,
shape, indptr, indices và data. Chuẩn hóa shape và hai mảng chỉ số sang
int64 để cùng dữ liệu trên hai độ rộng chỉ số có cùng định danh.

| Train | input_fingerprint của adapter v2 |
|---|---|
| Chính | `b88f18506edfc61b1cd925dc4ed4c359c83db0218f6119bb01d2806a67beaeed` |
| Dev70 | `847843649c057c48f1747fe5c8399deeebf0c7b363281911912158e8372c79f3` |

Loader dựng bitset user tạm thời cho các phim đủ support. Mỗi tập khác
nhau chỉ cần kiểm tra giao một lần, các lần sau phải có cùng count. Bước
này xác minh các luật được lưu. Nếu thay đổi đồng thời bảng, số dòng và
checksum, việc chứng minh không thiếu luật cần đối chứng đầy đủ như mục 15.
Checksum không xác thực người tạo artifact. Cần đo thêm peak RSS khi load
ở các ngưỡng thấp trong M03-D.

### Kết quả chạy lại sau sửa

| Train | m | Phim / cặp / bộ ba phổ biến theo đối chứng |
|---|---:|---:|
| Chính | 270 | 501 / 7678 / 23752 |
| Dev70 | 244 | 487 / 7068 / 20522 |

| Train | L | Luật đối chứng | Luật adapter | Đích phân biệt | Điểm có hỗ trợ trên 32 hàng | Sai khác luật hoặc điểm |
|---|---:|---:|---:|---:|---:|---:|
| Chính | 2 | 9931 | 9931 | 211 | 2769 | 0 |
| Chính | 3 | 78801 | 78801 | 216 | 3198 | 0 |
| Dev70 | 2 | 9218 | 9218 | 201 | 2558 | 0 |
| Dev70 | 3 | 68924 | 68924 | 208 | 2835 | 0 |

Tổng 11360 điểm có hỗ trợ trên 128 lượt chấm. Hai L dùng lại cùng 32 hàng
trong từng protocol. Chưa đánh giá NDCG, Coverage hoặc hiệu năng.

- 25 ca hồi quy mới thất bại trên v1, 51 test cũ đạt. Sau sửa thêm bốn
  ca về version, độ rộng chỉ số, đảo hàng và nhân đôi giao dịch. Toàn bộ
  80 test FP-Growth và 431 test repository đạt. Ruff check, Ruff format
  trên hai file Python M03 và uv lock --check đều đạt.
- Kiểm tra bổ sung ngoài pytest với 25 seed 101–125, mỗi seed sinh 20
  basket trên sáu phim bằng default_rng, xác suất chọn từng phim 0.5.
  Cả hai L khớp vét cạn ở s = 0.15, c = 0.40 (50 ca). Ở s = 0.30,
  c = 0.60, 100 ca đảo hàng hoặc nhân đôi giữ nguyên số luật và điểm
  của user tương ứng.
- AI hỗ trợ rà soát, sửa và chạy kiểm tra. Reviewer con người chưa xác nhận.
  Phạm vi C.1 không thay đổi D04, E01 hoặc model của TV1. Tích hợp runner,
  NoRuleRate, đo tài nguyên và chọn cấu hình trên validation thuộc M03-D.

## 17. M03-D · Phạm vi đã chốt với TV2

Mốc local trước đợt 1 gồm `4d62cfd` (adapter v2 và config), `ae514e3`
(test) và `4dac48e` (thiết kế và kiểm chứng A–C.1). Kết quả trước D
là 431 test, trong đó có 80 test M03. Các quyết định dưới đây thuộc
phạm vi làm việc của TV2. Chưa có phê duyệt thay mặt thành viên khác.

| ID | Quyết định | Giai đoạn |
|---|---|---|
| D-01 | CPU, ML-1M primary, s = 0.05, c = 0.30, L = 2, checkpoint v2 | D.1 |
| D-02 | Tiến trình mới, một lần làm nóng, năm lần fit/save và năm lần load pilot | D.2 |
| D-03 | Một worker, giới hạn 70% RAM khả dụng, dự phòng 2 GiB, 900 giây mỗi worker | D.2–4 |
| D-04 | Sáu cấu hình train-only, L = 2 rồi 3, với từng L giảm s từ 0.05 qua 0.02 xuống 0.01 | D.4 |
| D-05 | Kiểm tra ghi dở, ghi đồng thời, reload, refit và tính tái lập | D.3 |
| D-06 | Đăng ký adapter v2 trong E01, chờ review chung | Đợt 2 |
| D-07 | NoRuleRate riêng từ RecommendationResult, không chấm lại | Đợt 2 |
| D-08 | Validation một cấu hình pilot, không freeze, không chạy test ML-1M | Đợt 3 |
| D-09 | Giữ lưới 12 ô cho X01, tính pilot vào ngân sách nếu dùng để chọn cấu hình | X01 cùng nhóm |
| D-10 | Chỉ đánh giá giới hạn ML-20M, không tải hay huấn luyện | D.4 |

### Đợt 1 · Cách tái lập

Chạy từ thư mục gốc với môi trường locked, có extras eda và pipeline.
Dùng tên output mới mỗi lần. [Script M03](../../scripts/benchmark_fpgrowth_train.py)
dùng psutil đã có trong môi trường, đọc lại các hàm đo thời gian, working
set, chọn mẫu và latency của [M07](../../scripts/benchmark_usercf_train.py).
Không sửa script TV1, registry hay evaluator.

```powershell
.venv/Scripts/python.exe -B scripts/benchmark_fpgrowth_train.py data/processed/ml1m/warm_topk_v1 --output artifacts/m03/performance/replay.json
```

- Sao chép riêng manifest và tám file TRAIN_FILES vào thư mục tạm.
  Kiểm tra danh sách file, protocol và loader D03. Không cung cấp partition
  held-out cho worker. Xóa bản sao và checkpoint tạm khi kết thúc bình thường.
- Đếm trước bằng bitset như mục 15 cho cả sáu cấu hình. Sau mỗi fit, đối chiếu
  số luật với kết quả độc lập. Hash SHA-256 từng dòng luật theo thứ tự chuẩn
  dưới dạng số nguyên 64 bit little endian. Với bốn user mỗi nhóm warm,
  hash thêm mapping điểm đã sắp theo ID, phần model và phần fallback Top-20.
  So lại sau load, các lần fit cùng cấu hình và hai lần refit trên một instance.
  Đối chiếu số lượng cho sáu ô không thay thế phép so từng khóa ở mục 15.
- Mỗi lần fit/save và mỗi lần load chạy trong tiến trình riêng với các biến
  luồng BLAS/OpenMP đặt 1. Đo load train riêng. Đo wall time, CPU time, RSS
  trước/sau và đỉnh theo pha bằng helper M07 với khoảng lấy mẫu yêu cầu 2 ms.
  cProfile chạy riêng trên pilot. Không cộng các thời gian tích lũy lồng nhau.
- Worker dùng giới hạn nhỏ hơn giữa 70% RAM khả dụng ban đầu và RAM khả dụng
  trừ 2 GiB. Giám sát cây tiến trình khoảng 25 ms mỗi lượt, tính cả launcher
  Windows và tiến trình con. Tổng các đỉnh riêng là ước lượng bảo thủ, khác
  với RSS của một pha. Dừng nếu chạm giới hạn, còn dưới 2 GiB hay quá 900 s.
  Đây là giám sát theo mẫu, không đảm bảo ngăn mọi đỉnh ngắn giữa hai lượt.
  Worker lỗi làm dừng chuỗi. Giữ bằng chứng đã hoàn thành và bước bị lỗi.
- Dùng seed 42, mỗi nhóm 1–26, 27–110 và trên 110 positive lấy 48 user.
  Đo score trên 100, 1000 và toàn bộ phim chưa đánh giá. Dùng partition tổng
  hợp với observed train, nhãn rỗng, chỉ gọi wrapper D04 để đo K = 5, 20, 100.
  Mỗi truy vấn warm chạy năm lần sau tám lần làm nóng wrapper. Bốn user
  rỗng chỉ đo score trực tiếp 30 lần mỗi kích thước và kiểm tra wrapper từ chối.
  K = 100 phục vụ đo tải, không thay đổi K của benchmark ranking.
- Lượt đầu bị dừng chủ động vì tiến trình cha trên Windows chỉ báo khoảng
  4 MiB. Đã tái hiện bằng ca cấp phát 24 MiB, sửa để đo cây tiến trình và
  chạy lại từ đầu. Không sử dụng số liệu của lượt đầu để nghiệm thu.

### D.3 · Tình huống checkpoint

Hai tiến trình spawn đồng bộ ở barrier và ghi vào cùng đích với hai cấu hình
khác nhau. Yêu cầu đúng một lần thành công, lần còn lại nhận FileExistsError
và load ra đúng model thắng. Ba ca giả lập lỗi ghi ở NPZ, JSON và sidecar
phải khiến load thất bại. Kiểm tra thêm file bị cắt, kể cả NPZ đã tính lại
checksum, đường dẫn Unicode có khoảng trắng và bảo toàn file không liên quan.

Giữ cách tạo file độc quyền và ghi sidecar cuối của v2. Thư mục có thể lộ ra
trước khi đầy đủ, vì vậy chỉ chấp nhận sau khi loader kiểm tra thành công.
Nếu ghi lỗi, tạo thư mục mới để thử lại. Không cam kết giao dịch nguyên tử
cho cả thư mục hoặc độ bền khi mất điện.

### Kết quả pilot mặc định

Chạy Windows 11, Intel64 Family 6 Model 158, 8 CPU logic, RAM 15.87 GiB,
Python 3.12.10, NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.2 và psutil 7.2.2.
Máy có hoạt động nền. Kết quả có tính mô tả trên máy này. Báo cáo JSON
local ở `artifacts/m03/performance/run2.json`, không đưa artifact vào Git.
SHA-256 của script khi đo là
`662762dbe9c9063cceed148228027f421700da5c4469a221c4fa42a741f7870e`.
Fingerprint input trùng primary ở mục 16.

| Pha (5 lần) | Trung vị (s) | Trung bình (s) | Độ lệch chuẩn mẫu (s) | Min–max (s) |
|---|---:|---:|---:|---:|
| Fit | 9.7444 | 9.8377 | 0.1705 | 9.6982–10.0727 |
| Save | 0.0211 | 0.0402 | 0.0429 | 0.0201–0.1169 |
| Load v2 | 0.2199 | 0.2271 | 0.0166 | 0.2113–0.2499 |

Hai lần refit mất 9.938 và 10.622 s. Hash luật pilot
`ce3fc111fde9ae46951a9843c48a4e84c4295188bfdc4962a2eebdc6bb501b88`
và hash điểm/Top-20
`f9e590b5baf6c05027ef4acfa52458ee7fda13d9116f2138ecc98a0d84ac850e`
khớp qua các lần lặp và nạp lại. Lượt đầu có 348110 byte NPZ, 288 byte
JSON tham số và 801 byte sidecar. Thời gian save có một lần cao hơn rõ
rệt nên dùng trung vị để mô tả trường hợp điển hình.

Lượt cProfile riêng mất 19.17 s cho fit, trong đó mine tích lũy 17.96 s.
Thời gian tự thân của hàm dựng cây là 8.15 s, duyệt đường cha là 3.90 s.
Nếu cần tối ưu, nên kiểm tra chi phí dựng cây ở tầng cuối, nơi chỉ cần
count của các phần mở rộng. Chưa thay đổi thuật toán dựa trên số đo này.

| Nhóm | Score full p50 / p95 (ms) | D04 Top-20 p50 / p95 (ms) |
|---|---:|---:|
| 1–26 | 2.53 / 3.13 | 3.29 / 4.44 |
| 27–110 | 2.73 / 3.93 | 3.55 / 5.01 |
| >110 | 2.85 / 3.99 | 3.73 / 5.73 |
| 0 | 2.30 / 2.68 | Không thuộc warm |

Có 2520 yêu cầu score trực tiếp trên ba kích thước và 2160 yêu cầu D04
trên ba K. Gộp các K, wrapper có p50/p95/p99 bằng 3.74/7.64/9.04 ms.
Đây là độ trễ tính danh sách trong tiến trình, chưa bao gồm I/O dịch vụ.

### D.4 · Chi phí theo support và độ dài luật

Mọi dòng dùng c = 0.30. Số bộ ba và luật do oracle bitset xác định trước
khi fit. Với L = 2 không khai thác bộ ba. Các thời gian là trung vị nếu
có nhiều lần lặp, RSS là đỉnh lớn nhất trong pha qua các lần chạy. Cột
CPU chỉ tính pha fit. Kích thước gồm ba file checkpoint, đơn vị MiB.

| s | L | Bộ ba | Luật dự kiến | Lượt fit/load đủ | Fit / CPU (s) | Save / load (s) | RSS fit / load (MiB) | Checkpoint (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.05 | 2 | — | 9931 | 5 | 9.744 / 9.75 | 0.021 / 0.220 | 203.78 / 147.82 | 0.33 |
| 0.02 | 2 | — | 48276 | 1 | 32.378 / 32.33 | 0.046 / 0.512 | 234.39 / 158.76 | 1.50 |
| 0.01 | 2 | — | 100758 | 1 | 56.774 / 56.75 | 0.078 / 0.871 | 234.51 / 174.07 | 3.10 |
| 0.05 | 3 | 23752 | 78801 | 3 | 22.682 / 22.69 | 0.077 / 0.649 | 203.61 / 163.14 | 2.96 |
| 0.02 | 3 | 654881 | 1685569 | 1 | 243.319 / 243.02 | 1.275 / 11.721 | 354.52 / 536.67 | 63.96 |
| 0.01 | 3 | 4182877 | 9241256 | 0 | Timeout worker fit | Không đo | Không đo đủ pha | Không có |

Lần chạy thứ hai đã thử đủ sáu cấu hình. Năm cấu hình đầu hoàn thành
11 lượt fit/save và 11 lượt load, khớp số luật đối chứng và hash tương ứng.
Worker cuối dừng ở giới hạn 900 s tính từ lúc khởi động tiến trình, gồm
cả import, đọc dữ liệu và các bước của worker fit. Đỉnh cây tiến trình
đã quan sát là 633520128 byte (604.17 MiB), dưới hạn mức 7031862476 byte.
Không có kết quả fit hoàn chỉnh cho ô này. Không dùng 900 s làm thời gian
fit hay 604.17 MiB làm dự báo bộ nhớ cần để hoàn tất. Báo cáo lưu 22 bản
ghi cùng trường error và active, script trả mã lỗi có chủ đích khi chạm
ngân sách. Không tăng timeout, đổi tham số hay gán điểm cho ô đó.

Ở s = 0.02, cho phép L = 3 làm số luật tăng gần 35 lần so với L = 2.
Đỉnh RSS nạp checkpoint vượt đỉnh fit. Khi nạp, bộ kiểm tra count và các
mảng NPZ tồn tại cùng chỉ mục đang được dựng. Cần tính ngân sách cho cả
load nếu dùng checkpoint trong dịch vụ. Chưa tách riêng đóng góp của
từng cấu trúc vào RSS. Thời gian một lần đo không đại diện phân phối.

### Khả năng mở rộng ML-20M

Theo [quy mô gốc được M07 ghi nhận](usercf.md), trục raw có 138493 user
và 27278 phim. Nếu dùng đủ hai trục, riêng biểu diễn bitset đặc một bit
mỗi cặp cần khoảng 450.35 MiB trước chi phí object. Thực tế loader chỉ
dựng mask cho phim đủ support và số bit phụ thuộc user cuối cùng có phim
đó. Trong kịch bản mọi rating đều thành positive và dùng chỉ số 32 bit,
20000263 phần tử CSR cần khoảng 95.37 MiB cho data và indices, chưa tính
indptr, bản sao model, cây, các đường điều kiện hoặc chỉ mục luật.

Không ngoại suy thời gian theo tỷ lệ số rating. Độ dài basket, số phim
đạt ngưỡng, giao các tập user và mức chia sẻ tiền tố đều có thể thay đổi.
Trước X03 cần kiểm tra lại protocol rating nửa sao, khảo sát phân phối
train thực, đếm cặp và đánh giá chi phí bộ ba trước khi quyết định chạy.
Không tải hay xử lý ML-20M trong đợt này.

### Kết luận đợt 1 và kiểm tra cuối

Giữ pilot mặc định cho bước tích hợp. Cấu hình s = 0.01, L = 3 chưa được
chứng minh khả thi trong ngân sách. Trước X01 nên kiểm tra việc bỏ bước
dựng cây ở tầng cuối bằng đối chứng M03-C, rồi đo lại dưới cùng giới hạn
nếu TV2 cho phép tối ưu. Không tự loại ô này khỏi lưới. Tăng Confidence
không giảm công việc khai thác ban đầu vì adapter lọc luật sau mining.

Đã thêm 8 ca reliability và 7 ca [kiểm tra benchmark](../../tests/unit/test_fpgrowth_benchmark.py).
Toàn repo đạt 446 test trong 21.99 s, Ruff check, kiểm tra format ba file
Python đợt 1, uv lock --check và uv pip check đều đạt. AI hỗ trợ triển khai
và đo. Cần reviewer độc lập xác nhận phương pháp và số liệu. Chưa sửa mã
TV1 hoặc E01, chưa chạy validation, tuning hoặc test ML-1M.

## 18. M03-D.4.1 · Đếm trực tiếp ở tầng cuối (A+B)

Baseline local gồm `2cbaf7e` (kiểm tra độ tin cậy checkpoint) và
`571f5d0` (benchmark và tài liệu đợt 1). Mục 17 giữ kết quả trước tối ưu.
M03-D.4.1 chỉ đổi cách khai thác tầng cuối, thêm chẩn đoán và kiểm chứng.

### Quyết định đã chốt với TV2

| ID | Nội dung |
|---|---|
| OPT-01–03 | Giữ FP-Growth tự triển khai, cộng support có trọng số ngay trên đường cha khi chỉ còn một item được phép thêm, không tạo prefix trung gian ở tầng này |
| OPT-04–05 | Giữ bảng count và chỉ mục luật hiện tại. Chỉ cân nhắc sinh luật ngay khi khai thác triple nếu chi phí còn vượt ngân sách |
| OPT-06–08 | Bitset dùng cho đối chứng và kiểm tra checkpoint. Một tiến trình CPU tại một thời điểm, giữ format và model version 2 |
| OPT-09–10 | Giữ giới hạn worker 900 s, 70% RAM khả dụng, dự phòng 2 GiB. Không thay đổi 12 ô tuning X01 |
| OPT-11–12 | Ghi tiến độ theo pha, kiểm tra tương đương toán học, checkpoint và benchmark trước khi kết luận |

### Vì sao không cần dựng cây cuối

Với hậu tố P và item x đang xét, mỗi node v trong header x đại diện
count[v] giao dịch có cùng đường cha trong cây điều kiện hiện tại.
Nếu item i nằm trên đường cha đó thì cả count[v] giao dịch đóng góp cho
P ∪ {x,i}. Vì basket không trùng item, mỗi đường chỉ cộng một lần cho i.
Các node x chia giao dịch chứa x thành những nhóm rời nhau. Cộng trên
mọi node cho đúng count của i trong cơ sở điều kiện của P ∪ {x}.

Khi |P| + 2 = L, thao tác còn lại chỉ là kiểm tra count ≥ m. Không còn
tập dài hơn cần khai thác, nên có thể bỏ danh sách prefix, bước chèn và
cây con cuối cùng. Thứ tự phát vẫn là count tăng, item index giảm khi hòa,
giống thứ tự đảo header. Khóa tập giữ thứ tự ID tăng. Khi còn hơn một tầng,
vẫn dựng cây điều kiện và sắp theo count cục bộ như cũ.

Với L = 2 chỉ tạo một cây gốc. Với L = 3 số cây giảm từ 1 + F₁ + F₂ xuống
1 + F₁. Tại s = 0.01, giảm từ 172324 xuống 1555 lần dựng cây theo cấu trúc
thuật toán. Vẫn phải đi qua các đường cha, lưu count tập phổ biến và tạo
chỉ mục. Không suy ra tỷ lệ tăng tốc từ số cây. Không đổi Confidence,
cách xếp hạng, lọc seen, fallback hoặc kiểm tra checkpoint.

### Theo dõi và kiểm chứng

- Observer riêng của benchmark ghi pha, thời gian tích lũy theo pha, RSS
  tại lần cập nhật và count tổng hợp. Cập nhật khi chuyển pha hoặc tối đa
  mỗi hai giây khi generator đi tới điểm báo tiến độ. Lưu file bằng thay
  thế sau khi ghi xong. Nếu worker lỗi, báo cáo giữ `last_progress` gần nhất
  khi có. RSS tại điểm này không đại diện peak RSS. Pha rules bao gồm
  tạo luật và chèn vào index, sort_index gồm hoàn tất index và mapping.
- Test so thứ tự và count với thuật toán dựng đủ cây ở 10 bộ basket có
  trọng số × 4 ngưỡng × 2 độ dài. Chặn gọi paths ở tầng cuối để phát hiện
  việc vô tình tái dựng cây. Kiểm tra prefix phân nhánh có tổng đúng m,
  observer giữ nguyên luật và lỗi timeout lưu được thông tin.
- Đối chứng lại mục 15 với Primary và Dev70 tại s = 0.05, c = 0.30,
  L = 2 và 3. Mọi khóa, count và 11360 điểm mẫu khớp khi đảo candidate,
  save và load. Chạy thêm seed 101–125 như mục 16, 50 ca vét cạn và
  100 ca biến đổi đạt. Với 50 cặp (seed,L), bản `571f5d0` và bản mới
  đọc được checkpoint v2 của nhau, khớp từng hàng luật và score mọi user toy.
- [Công cụ đối chứng](../../scripts/verify_fpgrowth_benchmark.py) lấy giao
  bitset từ positive train, không gọi FP-Tree. Với từng vế trái một hoặc
  hai phim theo thứ tự chỉ số, xét đích có đủ cặp phổ biến, kiểm tra count
  hợp và Confidence bằng số nguyên. Cập nhật SHA-256 lần lượt từng hàng
  int64 little endian để tránh lưu đồng thời hàng triệu luật đối chứng.
  So cả digest luật và số lượng. Tính điểm, thứ tự Top-20 và fallback độc
  lập trên cùng mẫu 12 user như mục 17, đối chiếu hash kết quả. Kiểm tra
  chữ ký các lượt fit và load với các lượt baseline có sẵn.

Tái lập từ thư mục gốc, dùng đường dẫn output mới nếu run3 đã có. Run2
là bằng chứng baseline local, không ghi đè file này.

```powershell
.venv/Scripts/python.exe -B scripts/benchmark_fpgrowth_train.py data/processed/ml1m/warm_topk_v1 --output artifacts/m03/performance/run3.json
.venv/Scripts/python.exe -B scripts/verify_fpgrowth_benchmark.py data/processed/ml1m/warm_topk_v1 artifacts/m03/performance/run3.json artifacts/m03/performance/run2.json
```

### Kết quả run3 trên train ML-1M primary

Cùng máy, fingerprint, checkpoint v2, c = 0.30, số lần lặp và ngân sách
như mục 17. Với s = 0.05 lấy trung vị của 5 lượt cho L = 2, 3 lượt cho
L = 3. Các ô khác chạy một lần. RSS là đỉnh lớn nhất trong pha. Tỷ số
fit là thời gian run2 chia run3, không tính cho ô thiếu baseline hoàn chỉnh.

| s | L | Luật | Fit trước (s) | Fit sau (s) | Tăng tốc | Load sau (s) | RSS fit / load sau (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.05 | 2 | 9931 | 9.744 | 3.393 | 2.87× | 0.236 | 203.82 / 147.96 |
| 0.02 | 2 | 48276 | 32.378 | 6.162 | 5.25× | 0.654 | 234.59 / 158.06 |
| 0.01 | 2 | 100758 | 56.774 | 7.500 | 7.57× | 1.186 | 234.23 / 175.02 |
| 0.05 | 3 | 78801 | 22.682 | 16.713 | 1.36× | 0.747 | 203.89 / 162.64 |
| 0.02 | 3 | 1685569 | 243.319 | 95.850 | 2.54× | 14.519 | 353.56 / 536.67 |
| 0.01 | 3 | 9241256 | Timeout worker | 283.757 | — | 78.795 | 1242.35 / 2122.20 |

**Cấu hình từng timeout.** Worker fit hoàn tất sau 301.47 s gồm cả
khởi động, nạp train, chữ ký kiểm tra và save. Worker load riêng mất
86.22 s. Cả hai dưới 900 s. Fit dùng 282.33 s CPU. Đo theo pha cho thấy
mining 247.42 s, sinh và chèn luật 32.89 s, hoàn tất chỉ mục 2.34 s.
Khai thác 1554 tập đơn, 170769 cặp và 4182877 bộ ba. Save mất 7.89 s,
đỉnh RSS 1482.13 MiB, checkpoint 351.79 MiB. Load là pha có RSS cao nhất,
khoảng 2.07 GiB. Không dùng đỉnh của lượt timeout trước làm mốc so RAM.

**Kiểm chứng.** 12 lượt fit/save và 12 lượt load thành công. Tất cả khớp
digest luật, count, điểm mẫu và Top-20 tính độc lập. Cả 22 bản ghi hoàn
chỉnh của run2 khớp chữ ký run3 theo cấu hình. Với ô s = 0.01, L = 3
chỉ có đối chứng độc lập, không có model baseline đã fit. Hash hàng luật
`5ee1b7a113e67f0859a287e02f704a2898afbcad124855f70608461f703e18c3`,
hash điểm và Top-20 `6301df893f33df084e2c3890fff926ad7badfeb8c3eb252fc84a9bb111ef741e`.
Lượt cProfile pilot chỉ còn một lần dựng cây so với 502 lần ở run2.

**Giới hạn.** A+B giảm thời gian fit, không thay đổi logic load hoặc
score. Trung vị load pilot tăng từ 0.220 lên 0.236 s. P50/P95/P99 D04
gộp các K ở pilot là 4.51/9.66/12.81 ms so với 3.74/7.64/9.04 ms trước.
Không đủ lượt chạy latency độc lập để quy chênh lệch này cho thay đổi
mining. Chưa có bằng chứng giảm đáng kể peak RAM. Chưa cần chuyển sang
streaming hoặc đổi layout chỉ mục để đạt ngân sách đã chốt. Cần lưu ý
bộ nhớ load nếu triển khai dịch vụ. Không kết luận chất lượng gợi ý.

AI hỗ trợ tối ưu và kiểm tra. Toàn repo đạt 455 test trong 24.95 s,
Ruff check, Ruff format trên năm file Python liên quan, uv lock --check
và uv pip check đạt. Chờ xác minh độc lập của reviewer. Chưa tích hợp
registry E01, chưa chạy validation, tuning hoặc test ML-1M.

## 19. M03-D.4.2 · Kiểm chứng bằng chứng thực nghiệm

### Phân biệt tính đúng của thuật toán và tính hợp lệ của report

Trong review D.4.1, phép vét cạn ngoài pytest dùng bốn item, mọi tổ hợp
có lặp gồm bốn basket trong 16 basket có thể có, kể cả basket rỗng.
Với m từ 1 tới 4 và L bằng 2 hoặc 3, có 3876 × 4 × 2 = 31008 phép so
sánh. Đếm trực tiếp bằng quan hệ tập con cho kết quả khớp về tập, count
và tính duy nhất. Tuy nhiên verifier cũ vẫn nhận một số bản sao báo cáo
sai metadata, thiếu lượt hoặc sai thống kê. D.4.2 xử lý các lỗi đó mà
không đổi mining, scoring hoặc checkpoint.

| Phát hiện | Thay đổi và điều kiện từ chối |
|---|---|
| R01 · Nguồn dữ liệu | Kiểm tra protocol chính, processed và train split fingerprint, phiên bản 2, fingerprint tính lại từ hai mapping và CSR. Đối chiếu phiên bản package, môi trường, seed, tài nguyên và SHA-256 nguồn với quy ước từng lần chạy |
| R02 · Cấu trúc báo cáo | Kiểm tra chính xác thứ tự, tham số và số cặp fit/load. Từ chối thiếu hoặc thừa lượt, dùng cùng báo cáo hai lần, timeout sai bước, report tối ưu còn lỗi, thời gian pha thiếu hoặc ngoài miền |
| R03 · Thống kê mining | Đếm độc lập singleton, cặp và bộ ba trước khi lọc Confidence. Đối chiếu preflight cả hai report, progress fit của run3, số luật, hash bảng luật và hash điểm/Top-20 |
| R04 · Progress | Mỗi worker được truyền một thư mục mới trong vùng tạm của benchmark. Worker độc lập mặc định chỉ giữ trạng thái trong RAM. Không ghi vào thư mục cha của dữ liệu |
| R05 · Hồi quy | Thử report synthetic hợp lệ và các bản bị thay đổi, kể cả khi nhiều bản ghi cùng khai sai một giá trị. Kiểm tra riêng lỗi I/O, thư mục đã tồn tại, progress bị hỏng và dừng worker |

### Hợp đồng đối chiếu run2 và run3

Theo thứ tự (s,L) = (0.05,2), (0.02,2), (0.01,2), (0.05,3), (0.02,3),
(0.01,3), số cặp fit/load của run2 là 5,1,1,3,1,0 và của run3 là
5,1,1,3,1,1. Run2 có 22 record, giữ lỗi timeout và active bằng
`["fit",1,3]`. Run3 có 24 record, active bằng null và không có error.
Preflight, warmup, latency và profile được kiểm tra riêng. Run2 chưa ghi
progress và phiên bản pandas. Không suy diễn hai trường này cho run2.

Mỗi triple phổ biến có ba hướng đích có thể xét. Oracle chỉ tăng số bộ
ba khi i < j < k, kể cả khi cả ba hướng đều trượt Confidence. Thống kê
cho L = 2 có số bộ ba bằng 0. Các digest về luật và điểm vẫn được tính
riêng theo mục 18.

Verifier này dành cho baseline lịch sử run2. Định danh HEAD và hash file
nguồn của hai lần đo được lưu riêng vì working tree lúc đo chưa commit.
Ở lần chạy lại bằng script mới, verifier đối chiếu hash script và adapter
với checkout hiện tại. Config, lockfile và hai helper TV1 phải giữ nguyên
hash gốc. Đổi môi trường hoặc kiểu xuống dòng có thể làm kiểm tra so sánh
thất bại. Khi đổi baseline cần thiết lập mốc mới, không bỏ kiểm tra.
Các kiểm tra phát hiện bất nhất, không xác thực tác giả hoặc chứng minh
độc lập mọi thời gian đo. SHA-256 của hai báo cáo gốc trước và sau đều giữ nguyên.

| Artifact local | SHA-256 |
|---|---|
| `artifacts/m03/performance/run2.json` | `a5bbe98b05a9a3049aec63d967e8c90e54ef62869984aa022c568fb23e794621` |
| `artifacts/m03/performance/run3.json` | `fcc3b993b5f37635f2e78731a140ac9f45ee5d2e76106cb30dfe1b81eb69244c` |

### Tiến độ và lỗi khi chạy

Nếu ghi progress lỗi, worker lưu `progress_error` trong bộ nhớ và tiếp tục
đo. Nếu worker bị dừng, báo cáo có thể chỉ còn snapshot gần nhất. Tiến trình
cha ghi `parent_observation` gồm lý do dừng, thời gian, RSS hiện tại, đỉnh
và ngưỡng. Đây là quan sát độc lập với callback của thuật toán, kể cả khi
mining chưa phát ra tập mới. Không cam kết cập nhật count đúng mỗi hai giây.
Đọc snapshot lỗi không được thay thế lỗi gốc của worker.

### Bằng chứng D.4.2

Chạy lệnh verifier thứ hai ở mục 18 trên hai file gốc. Cả sáu cấu hình
khớp đối chứng train-only, gồm 4182877 triple và 9241256 luật tại s = 0.01,
L = 3. Kiểm tra thực tế bổ sung một worker fit/save và một worker load
pilot trong thư mục tạm. Cả hai có progress complete và cùng chữ ký 9931
luật với run3. Không chạy lại sáu phép đo hiệu năng hoặc thay bảng mục 18.

[42 ca kiểm tra verifier](../../tests/unit/test_fpgrowth_verifier.py) và
[14 ca kiểm tra benchmark](../../tests/unit/test_fpgrowth_benchmark.py) đạt.
Toàn repository đạt 501 test trong 36.78 s. Ruff check, format sáu file
Python M03, uv lock --check và uv pip check đạt. AI hỗ trợ sửa và kiểm tra,
chờ review độc lập của con người. Không dùng dữ liệu validation hay test
ML-1M, chưa thay đổi E01 hoặc mã nguồn TV1.

## 20. M03-D đợt 2 · Tích hợp E01

D.5 đăng ký `fpgrowth` phiên bản `2` cùng POP, ItemCF, Content và UserCF.
Runner lấy tham số từ `configs/models/fpgrowth.json` (support 0.05,
confidence 0.30, độ dài tối đa 2). Đây là cấu hình pilot. Khi kiểm tra
validation trước freeze, E01 kiểm tra metadata D04, đối chiếu version,
params và SHA-256 của `rules.npz` trong `checkpoint/fpgrowth.json` với
config và manifest. Khi nạp lại, adapter tiếp tục kiểm tra fingerprint train.

D.6 ghi `metrics.json` với ba trường trong `model_diagnostics` riêng cho
FP-Growth. Mỗi user eligible được chấm một lần. Đếm các kết quả có
`supported_candidate_count == 0` vào `no_rule_user_count`, rồi chia cho
`users_evaluated` để lấy `no_rule_rate`. E01 yêu cầu cohort đầy đủ và
khác rỗng. User có một phim được luật hỗ trợ vẫn có thể cần fallback ở K=5.
Nếu mọi đích của luật đã được đánh giá, user đó thuộc nhóm no-rule.

Verifier đối chiếu mẫu số với cohort, kiểm tra kiểu, miền giá trị và phép
chia. Parquet chỉ giữ user_id, k, precision, recall, ndcg và novelty nên
không thể tính lại tử số độc lập từ Parquet. Khi cần kiểm chứng tử số,
đối chiếu kết quả chấm trên validation với cùng train và cấu hình.

Tái lập trên fixture tổng hợp từ thư mục gốc với môi trường pipeline và eda.

```powershell
.venv/Scripts/python.exe -m pytest -q tests/integration/test_e01_adapters.py tests/integration/test_evaluator.py
```

Hai dãy (0,10) và (5,5) cho tỷ lệ 1/2 và 0 ở từng K và khi chạy chung
5, 10, 20. Dãy (0,0) cho tỷ lệ 1. Test tích hợp chạy vòng lưu, freeze và
nạp lại với partition tổng hợp, kiểm tra đích đã thấy và fallback một phần.
Toàn bộ suite sau đồng bộ main đạt 535 test. AI hỗ trợ tích hợp và viết
regression test. Nhóm chưa xác nhận độc lập công thức và bằng chứng.
D.7 dành cho pilot validation ML-1M. Đợt này chưa freeze hay mở test ML-1M.

## 21. M03-D.7 · Pilot validation ML-1M

### 21.1. Phạm vi và tái lập

Ngày 22/12/2026 UTC, chạy tuần tự một lần cho mỗi model trên CPU với
`warm_topk_v1`. FP-Growth v2 dùng support 0.05, confidence 0.30, max_len 2.
POP v1 dùng cấu hình mặc định. Cả hai xác định, chỉ fit train, positive từ
4 sao, loại mọi phim đã đánh giá và xếp toàn bộ ứng viên. Novelty dùng α = 1.
Không tuning, chạy dev70, freeze hay mở test ML-1M. Nếu dùng kết quả để
chọn cấu hình tại X01, tính ô pilot vào ngân sách 12 cấu hình.

Hai lệnh đã dùng từ repo root, mỗi lệnh tạo một run mới khi tái lập.

```powershell
uv run --locked --extra eda --extra pipeline python -m movie_rec.evaluation data/processed/ml1m/warm_topk_v1 --model fpgrowth
uv run --locked --extra eda --extra pipeline python -m movie_rec.evaluation data/processed/ml1m/warm_topk_v1 --model pop
```

Artifact local dưới `artifacts/ml1m/warm_topk_v1/` gồm hai thư mục
`fpgrowth/20261222T045832Z-55336dd34843/` và `pop/20261222T045836Z-4c1f4198cdf6/`.
Giữ checkpoint, Parquet và raw ID tại máy. Cả hai manifest ghi cùng
commit `9a4d484b2e2e73005027a80cf4762fe944315c76`, processed fingerprint
`515f4540dd4f562784b410c8423befa2b8d0a2565d3a4790b35db1795a30cf9c`
và source hash `a530f6c49ffd31154cefb9598fc8e7756233e45ee846ab38864ef3945532b3b2`.
Windows 11, Intel64 Family 6 Model 158, Python 3.12.10, NumPy 2.5.5,
SciPy 1.18.1, pandas 3.1.2, PyArrow 26.0.1. Xem manifest để đối chiếu lock hash.

### 21.2. Smoke trước pilot

Sắp xếp ổn định user eligible theo số positive train tăng dần, chọn vị trí
0, 246 và 491. Fit riêng, save rồi load. Điểm và kết quả Top-20 giống nhau
sau reload. Điểm thuộc (0,1], đúng candidate, đủ 20 phim khác nhau chưa
được user đánh giá. Đối chiếu thứ tự theo điểm giảm, ID tăng khi hòa,
sau đó nối phim chưa có điểm theo popularity giảm và ID tăng.

| Positive train | Ứng viên | Có điểm từ luật | Slot fallback@20 |
|---:|---:|---:|---:|
| 1 | 3658 | 5 | 15 |
| 103 | 3533 | 100 | 0 |
| 1209 | 2255 | 13 | 7 |

### 21.3. Ranking trên 492 user eligible

Theo trường cohort trong metrics.json của pilot, hai model đánh giá cùng
492 user trên tổng số 1134 user có sự kiện validation. Mỗi user chỉ thuộc
một hàng trong bảng dưới đây.

| Phân loại | User | Tỷ lệ trên 1134 user |
|---|---:|---:|
| Chưa có rating train (cold user) | 611 | 53.88% |
| Có lịch sử train nhưng không có positive validation | 31 | 2.73% |
| Đủ điều kiện đánh giá | 492 | 43.39% |

Validation có 100021 sự kiện và 16 phim chưa xuất hiện trong train. Sau
khi lọc còn 12648 cặp user–phim relevant. Mỗi user eligible có từ 2222
đến 3658 ứng viên, tổng cộng 1680231 lượt. NoRuleRate bằng 0 chỉ áp dụng
cho nhóm warm đủ điều kiện. Pilot chưa đo khả năng phục vụ cold users.

| Model | K | Precision | Recall | NDCG | Novelty (bit) |
|---|---:|---:|---:|---:|---:|
| FP-Growth | 5 | 0.128049 | 0.027073 | 0.129956 | 8.200912 |
| POP | 5 | 0.122358 | 0.027832 | 0.130589 | 8.040860 |
| FP-Growth | 10 | 0.116463 | 0.046069 | 0.125856 | 8.327958 |
| POP | 10 | 0.113618 | 0.047749 | 0.126124 | 8.187647 |
| FP-Growth | 20 | 0.104065 | 0.081921 | 0.125689 | 8.495464 |
| POP | 20 | 0.097663 | 0.084029 | 0.123436 | 8.391963 |

NDCG@10 của FP-Growth thấp hơn POP 0.00026734 (khoảng 0.21% tương đối,
tính trước làm tròn). Trong so sánh theo user, FP-Growth cao hơn ở 97,
bằng ở 281 và thấp hơn ở 114. Precision và Novelty cao hơn ở cả ba K,
Recall thấp hơn cả ba K. Precision chia số hit cho K, Recall chia cho số
phim relevant của từng user nên chênh lệch macro có thể trái dấu.
NDCG@20 tăng 0.002253 nhưng metric chính vẫn là NDCG@10.

### 21.4. Luật, fallback và độ phủ

NoRuleRate = 0/492. Mỗi user có ít nhất một ứng viên được hỗ trợ.
Luật cho điểm 39,790/1,680,231 lượt ứng viên (2.368%), POP cho điểm 100%.
Chỉ một phần nhỏ catalog có điểm nhưng thường đủ để lấp Top-10.

| K | User cần fallback | Slot fallback / thực trả | Slot từ luật | Phim phân biệt trước → sau | Coverage trước → sau | POP |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | 1 (0.203%) | 4/2460 (0.163%) | 2456 | 98 → 98 | 2.676% → 2.676% | 82 (2.239%) |
| 10 | 2 (0.407%) | 14/4920 (0.285%) | 4906 | 142 → 142 | 3.878% → 3.878% | 121 (3.304%) |
| 20 | 8 (1.626%) | 59/9840 (0.600%) | 9781 | 190 → 206 | 5.188% → 5.625% | 184 (5.025%) |

Mẫu số coverage là 3662 phim. POP không dùng fallback. Ở K=10, fallback
không tăng số phim phân biệt trên toàn cohort. Tỷ trọng slot đo nguồn đề
xuất, không đo đóng góp nhân quả vào NDCG. Tập luật chỉ có 211 đích nên
coverage trước fallback bị giới hạn ở khoảng 5.76% với cấu hình này.

### 21.5. Phân tích mô tả theo lịch sử

Chia thứ tự ổn định ở mục 21.2 thành ba phần bằng nhau, giữ thứ tự D04
khi hòa. Mốc 154 xuất hiện ở hai nhóm do đồng hạng. Mỗi nhóm có 164 user
và NoRuleRate bằng 0.

| Positive train | User cần fallback@10 | NDCG@10 FP-Growth | NDCG@10 POP |
|---|---:|---:|---:|
| 1–65 | 2 | 0.162136 | 0.172080 |
| 66–154 | 0 | 0.116223 | 0.106262 |
| 154–1209 | 0 | 0.099210 | 0.100029 |

Nhóm giữa tăng khoảng 0.00996, gần bù phần giảm 0.00994 ở nhóm ngắn.
Nhóm dài giảm khoảng 0.00082. Chênh lệch tổng nhỏ che khuất sự khác
nhau giữa các nhóm. Chưa kiểm định ý nghĩa thống kê hoặc khả năng khái
quát ngoài cohort này. Không dùng nhóm để thay đổi protocol.

### 21.6. Tài nguyên

| Model | Fit (s) | Recommend (s) | ms/user | Evaluation (s) | Peak RSS (MiB) | Checkpoint (byte) |
|---|---:|---:|---:|---:|---:|---:|
| FP-Growth | 2.726346 | 1.837049 | 3.734 | 2.273694 | 201.66 | 349199 |
| POP | 0.000343 | 5.005442 | 10.174 | 5.466219 | 154.08 | 36588 |

Evaluation đã gồm recommend, tách khỏi fit. RSS là đỉnh toàn tiến trình.
Thời gian một lượt cho thấy pilot chạy được trên máy này. Chưa đủ số lần
đo để kết luận về tốc độ tương đối giữa hai thuật toán.

### 21.7. Đối chứng độc lập

1. Chạy `runner.verify_validation` trên từng thư mục, đối chiếu config với
   `runner.resolve` và môi trường hiện hành tại thời điểm chạy. Hai file
   Parquet đều có 1476 dòng, tập ID tại từng K khớp chính xác 492 user D04.
2. Dùng ma trận positive train nhị phân X kiểu int64. Kiểm tra tổng cột
   khớp popularity. Giữ cột có `20 * count >= n_users_train` rồi nhân
   `X.T @ X` trên các cột này. Bỏ đường chéo. Với h là số đồng xuất hiện,
   giữ cặp khi `20 * h >= n_users_train`, xét từng chiều i → j khi
   `10 * h >= 3 * count[i]`. Khớp 7678 cặp, 9931 luật, 211 đích.
   So toàn bộ (i, j, h, count[i]) với singles trong rules.npz, pairs rỗng.
3. Load checkpoint với train. Cho mỗi user, trừ phim đã đánh giá khỏi
   catalog, lấy max h/count[i] trên các antecedent positive cho từng đích
   hợp lệ. Mapping điểm khớp adapter đã load ở cả 492 user. Đếm mapping
   rỗng để kiểm chứng NoRuleRate. Dựng hai ranking trực tiếp theo mục 21.2
   và thứ tự POP, không dùng hàm xếp hạng E01 cho phép đối chứng.
4. Từ relevant validation và các prefix, tính lại số hit/K, hit/số relevant,
   DCG nhị phân chia IDCG và trung bình −log₂((pop+1)/(Σpop+3662)).
   Sai số tuyệt đối lớn nhất so với Parquet xấp xỉ 3.55 × 10⁻¹⁵,
   dưới ngưỡng 10⁻¹². Macro khớp JSON qua verifier. Đếm lại user,
   slot, tổng candidate có điểm và hợp các phim trước/sau fallback ở từng K.

Đối chứng dùng chung loader và nhãn validation D04, không phải một split
độc lập. AI hỗ trợ thực thi, đối chứng và tổng hợp. TV2 và nhóm cần xác
nhận công thức, evidence local và cách diễn giải khi review.

## 22. M03-E.1 · Bàn giao FP-Growth v2

### Phạm vi review

So với main tại `86da8b8`, M03 bổ sung adapter CPU, cấu hình pilot, test,
công cụ đo train và kiểm tra báo cáo. FP-tree khai phá các mẫu phổ biến,
đếm trực tiếp phần mở rộng ở tầng cuối khi đạt giới hạn độ dài. Các luật
có một đích được lập chỉ mục theo vế trái. Xem mục 16 về checkpoint v2
và mục 18 về đối chứng tối ưu.

E01 đăng ký model trong runner, đếm user thiếu luật từ kết quả chấm sẵn
và kiểm tra tính nhất quán của checkpoint cùng diagnostic khi xác minh
validation. Giữ nguyên D03/D04, ranking, fallback, metric chung, schema
Parquet và các model của TV1. Reviewer có thể đối chiếu regression ở
`test_e01_adapters.py` và `test_evaluator.py` với mục 20.

### Kiểm tra bàn giao

Từ thư mục gốc, dùng Python 3.12.10 trên Windows với môi trường locked
đã cài extras eda và pipeline. Tạo thư mục tạm riêng cho từng lần pytest.

```powershell
.venv/Scripts/python.exe -m pytest -q --tb=short --basetemp "artifacts/t-$([guid]::NewGuid().ToString('N').Substring(0,10))" -o cache_dir=artifacts/m03-pytest-cache
.venv/Scripts/ruff.exe check .
uv lock --check
uv pip check
git diff --check origin/main
```

Lượt kiểm tra M03-E.1 sau khi cập nhật tài liệu đạt 535 test trong 28.59 s,
Ruff và kiểm tra diff đạt, lockfile hợp lệ và 62 package tương thích.
M03-E.1 tái sử dụng bằng chứng mục 14–21, giữ artifact ở local. Không
chạy lại benchmark hay pilot. Kiểm thử đường dẫn test của E01 dùng dữ liệu
tổng hợp. Chưa mở nhãn test thực tế.

### Giới hạn và trách nhiệm

Pilot chỉ đo một cấu hình trên warm cohort. Tập luật có 211 đích và
chưa có kiểm định ý nghĩa thống kê. Chưa huấn luyện ML-20M. Trước X01,
nhóm cần duyệt quy tắc xử lý hòa giữa các cấu hình ở mục 9, tính pilot
vào ngân sách nếu dùng để lựa chọn và duyệt freeze trước test.

AI hỗ trợ nghiên cứu, triển khai, viết test, đối chứng và tổng hợp tài liệu.
TV2 đã chốt phạm vi pilot và phương án bàn giao. Reviewer độc lập cần kiểm
tra nguồn, mẫu số support, cách phá hòa, fixture và bằng chứng local ở
mục 21.7. Chờ CI trên PR và phê duyệt của PM trước khi merge.
