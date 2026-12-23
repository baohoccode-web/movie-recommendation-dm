# X02 · Phân tích kết quả nghiên cứu MovieLens 1M

23/12/2026 · [X01 final test](x01_final_results.md) · [Validation X01-B](x01_b_validation.md) · [Cấu hình X01-C](x01_c_final_config.md)

## 1. Kết luận chính

- LightGCN có NDCG@10 cao nhất theo trung bình ba seed (0,243641), hơn POP 17,0% tương đối. EASE đạt 0,241255, chỉ thấp hơn 0,002386 điểm tuyệt đối, đồng thời dẫn đầu NDCG@5 và @20, Recall@10 và @20.
- BPR-MF có catalog coverage cao nhất trong các phương pháp vượt POP về NDCG@10 (17,79%). EASE có novelty cao nhất trong nhóm này (8,934 bit). Content đạt độ phủ và novelty cao nhưng relevance thấp trên cả ba K.
- UserCF vượt ItemCF về NDCG, Recall, catalog coverage và novelty trên cả ba K của final test, với thời gian fit và recommend dài hơn. LightGCN có NDCG@10 cao hơn BPR-MF ở cả ba seed và SD nhỏ hơn, nhưng độ phủ và novelty thấp hơn.
- Trong nhóm 125 user có 1–20 positive train, LightGCN đạt NDCG@10 0,301035, cao nhất trong tám model. Với nhóm 459 user có trên 100 positive train, EASE đạt 0,239808, cao nhất trong nhóm này. Đây là phân tích mô tả trên warm test cohort.

## 2. Thiết kế và cách đọc evidence

Theo [project charter](01_project_charter.md), [research questions](02_research_questions.md), [protocol](06_evaluation.md) và [D04](15_shared_data_contract.md), benchmark chính dùng `warm_topk_v1`, global temporal split 80/10/10, positive rating ≥4, full ranking trên catalog train loại mọi prior rating (test loại cả validation observed). Model được fit từ train, khóa cấu hình ở validation rồi đánh giá checkpoint đã freeze trong X01-D. NDCG@10 là metric chính. Processed fingerprint `515f4540dd4f562784b410c8423befa2b8d0a2565d3a4790b35db1795a30cf9c` khớp X01 và bundle train đã kiểm tra.

Validation có 492 user, 1.680.231 candidate pairs, 12.648 relevant pairs. Final test có 990 user, 3.388.756 candidate pairs, 43.482 relevant pairs, catalog 3.662 phim. Hai partition khác nhau về thời gian và thành phần cohort. Chẳng hạn, trung bình số relevant/user là 25,71 ở validation và 43,92 ở test. Chênh lệch giá trị metric giữa hai partition có thể phản ánh các khác biệt này, nên chỉ so model trong cùng partition.

12/12 final test run đã hoàn thành. Sáu model deterministic có một run/model, BPR-MF và LightGCN có ba run/model (seed 42, 123, 2026). Bảng chất lượng dùng mean của từng metric trên ba seed của neural và giá trị duy nhất cho các model còn lại. Precision/Recall/NDCG là macro theo user. Precision = hit/K, Recall = hit/số relevant, NDCG đo vị trí hit có discount theo thứ hạng và chuẩn hóa bằng DCG lý tưởng. Catalog coverage là tỷ lệ phim khác nhau được đề xuất trên toàn catalog train, tính riêng trước/sau fallback. Novelty là macro mean của −log₂[(cᵢ+1)/(Σcⱼ+3.662)] trên danh sách thực trả, với cᵢ là số positive train của phim và α=1. Score coverage đo tỷ lệ candidate pairs có score hợp lệ. Fallback nối phim chưa có score theo popularity train khi danh sách supported thiếu K.

Phân tích giữ nguyên tập run đã duyệt, dùng số chưa làm tròn từ JSON, chỉ làm tròn để trình bày. Mean ± SD sử dụng sample SD (n−1). SD qua ba seed thể hiện dao động do seed trên cùng protocol; chưa có CI theo user hay kiểm định ý nghĩa thống kê. Các nhận xét sau là mô tả benchmark đã quan sát, với giả thuyết giải thích từ đặc điểm thuật toán.

## 3. So sánh toàn bộ model trên final test

| Model | K | Precision | Recall | NDCG | Novelty (bit) | Cov. before | Cov. after |
| --- | --- | --- | --- | --- | --- | --- | --- |
| POP | 5 | 0.215152 | 0.031894 | 0.223696 | 8.038153 | 0.025669 | 0.025669 |
| POP | 10 | 0.191111 | 0.055395 | 0.208176 | 8.181648 | 0.039596 | 0.039596 |
| POP | 20 | 0.166212 | 0.089946 | 0.195125 | 8.383805 | 0.061715 | 0.061715 |
| ItemCF | 5 | 0.238990 | 0.037451 | 0.251477 | 8.371814 | 0.045877 | 0.045877 |
| ItemCF | 10 | 0.208990 | 0.058589 | 0.230327 | 8.483117 | 0.067176 | 0.067176 |
| ItemCF | 20 | 0.182525 | 0.096713 | 0.215986 | 8.651075 | 0.100492 | 0.100492 |
| UserCF | 5 | 0.238384 | 0.038750 | 0.252102 | 8.442083 | 0.069088 | 0.069088 |
| UserCF | 10 | 0.214848 | 0.065668 | 0.236302 | 8.565079 | 0.094757 | 0.094757 |
| UserCF | 20 | 0.188232 | 0.107696 | 0.223417 | 8.743754 | 0.126707 | 0.126707 |
| Content | 5 | 0.025051 | 0.002442 | 0.026610 | 13.280419 | 0.114691 | 0.114691 |
| Content | 10 | 0.024646 | 0.004508 | 0.025734 | 13.475887 | 0.179956 | 0.179956 |
| Content | 20 | 0.023030 | 0.009818 | 0.025187 | 13.397334 | 0.265429 | 0.265429 |
| FP-Growth | 5 | 0.222828 | 0.032481 | 0.236467 | 8.188929 | 0.031404 | 0.031404 |
| FP-Growth | 10 | 0.199394 | 0.054202 | 0.219152 | 8.304460 | 0.043965 | 0.045603 |
| FP-Growth | 20 | 0.172929 | 0.095347 | 0.205044 | 8.477547 | 0.055161 | 0.066357 |
| EASE | 5 | 0.245859 | 0.043038 | 0.260424 | 8.770554 | 0.112780 | 0.112780 |
| EASE | 10 | 0.215960 | 0.073290 | 0.241255 | 8.934169 | 0.151283 | 0.151283 |
| EASE | 20 | 0.187980 | 0.124200 | 0.229676 | 9.140462 | 0.199072 | 0.199072 |
| BPR-MF | 5 | 0.242155 | 0.040518 | 0.257310 | 8.722700 | 0.127890 | 0.127890 |
| BPR-MF | 10 | 0.214444 | 0.067861 | 0.238540 | 8.870161 | 0.177863 | 0.177863 |
| BPR-MF | 20 | 0.186094 | 0.112357 | 0.224967 | 9.055928 | 0.243492 | 0.243492 |
| LightGCN | 5 | 0.245387 | 0.043642 | 0.258530 | 8.517956 | 0.086383 | 0.086383 |
| LightGCN | 10 | 0.221953 | 0.070860 | 0.243641 | 8.686894 | 0.126161 | 0.126161 |
| LightGCN | 20 | 0.189074 | 0.113055 | 0.227859 | 8.906582 | 0.184690 | 0.184690 |

Coverage hiển thị dạng tỷ lệ 0–1, novelty bằng bit. Xem [X01 §2–4](x01_final_results.md) cho SD của mọi metric ở từng K và từng seed.

![NDCG ở ba giá trị K trên final test](../reports/figures/x02_ml1m/01_ranking.png)

**Hình 1.** Chất lượng ranking tại K=5, 10, 20 trên cùng 990 user final test. Model được sắp theo NDCG@10, neural biểu diễn mean ba seed.

### Ranking quality

- Thứ tự NDCG@10 là LightGCN > EASE > BPR-MF > UserCF > ItemCF > FP-Growth > POP > Content. Sáu trong bảy model cá nhân hóa vượt POP. Khoảng cách EASE–BPR-MF là 0,002715 điểm, LightGCN–BPR-MF là 0,005101 điểm; ba giá trị đầu khá gần nhau.
- EASE có Precision@5 cao nhất (0,245859), NDCG@5 cao nhất (0,260424), Recall@10 (0,073290) và Recall@20 (0,124200) cao nhất. LightGCN có Recall@5 cao nhất (0,043642), Precision@10 (0,221953) và @20 (0,189074) cao nhất. EASE cũng có NDCG@20 cao nhất (0,229676). Thứ hạng phụ thuộc cutoff và metric, nên benchmark không xác lập một winner cho mọi mục tiêu.
- Từ K=5 sang 20, Recall và catalog coverage tăng ở cả tám model, Precision và NDCG giảm. Danh sách dài hơn có thêm cơ hội thu hồi relevant nhưng tỷ lệ hit và chất lượng xếp hạng chuẩn hóa ở các vị trí sâu hơn thấp hơn trên cohort này. Ví dụ EASE tăng Recall từ 0,043038 lên 0,124200, trong khi Precision từ 0,245859 giảm còn 0,187980. Coverage và recall tăng phù hợp với top-K mở rộng trên cùng ranking.
- Most Popular là baseline khá mạnh (NDCG@10 0,208176). FP-Growth tăng NDCG@10 0,010976 và Precision@10 0,008283 so với POP, nhưng Recall@10 thấp hơn 0,001193. Content có NDCG@10 0,025734 và Recall@10 0,004508, thấp rõ rệt về mặt mô tả.

### Coverage, novelty và trade-off

![Coverage và novelty của các model theo thứ tự NDCG@10](../reports/figures/x02_ml1m/02_tradeoff.png)

**Hình 2.** Final test K=10, model sắp theo NDCG (giá trị cạnh tên), hai trục thể hiện catalog coverage sau fallback (%) và novelty (bit). Mean ba seed đối với neural.

- POP có novelty thấp nhất ở mọi K, coverage@10 3,96% (145/3.662 phim). FP-Growth có coverage@10 4,56% sau fallback, novelty 8,304 bit. Cả hai có khuynh hướng đề xuất tập phim phổ biến hơn các model CF/latent trong benchmark.
- BPR-MF có coverage@10 17,79% và @20 24,35%, cao nhất trong nhóm có NDCG cao hơn POP. EASE có coverage@10 15,13%, novelty 8,934 bit và NDCG chỉ thấp hơn LightGCN 0,002386. LightGCN đạt coverage@10 12,62%, novelty 8,687 bit.
- Content đạt coverage@10 18,00%, @20 26,54% và novelty@10 13,476 bit, cao nhất toàn bộ benchmark. Giá trị này cho biết model đề xuất phim ít phổ biến hơn trong train, trong khi Precision@10 chỉ 2,46%. Novelty và coverage tự thân chưa đo relevance, đa dạng trong một danh sách hay sự hài lòng của người dùng.

### Score coverage và fallback

| Model | Score coverage | Unsupported pairs | K=5 users/slots | K=10 users/slots | K=20 users/slots |
| --- | --- | --- | --- | --- | --- |
| POP | 1.000000 | 0 | 0/0 | 0/0 | 0/0 |
| ItemCF | 0.303813 | 2359207 | 0/0 | 0/0 | 0/0 |
| UserCF | 0.638209 | 1226022 | 0/0 | 0/0 | 0/0 |
| Content | 1.000000 | 0 | 0/0 | 0/0 | 0/0 |
| FP-Growth | 0.026271 | 3299731 | 1/5 | 6/26 | 14/137 |
| EASE | 0.943658 | 190930 | 0/0 | 0/0 | 0/0 |
| BPR-MF | 0.943658 | 190930 | 0/0 | 0/0 | 0/0 |
| LightGCN | 0.943658 | 190930 | 0/0 | 0/0 | 0/0 |

Score coverage cùng mẫu số 3.388.756 candidate pairs và không đổi theo K trong từng run. Mỗi cặp user/slot trong bảng biểu diễn số user có fallback / số vị trí fallback. Với các neural, diagnostics giống nhau ở cả ba seed.

POP và Content score toàn bộ candidate. UserCF hỗ trợ 63,82% và ItemCF 30,38%, dù không cần fallback ở cả ba K. EASE/BPR-MF/LightGCN cùng hỗ trợ 94,37%, bỏ đích không có positive train theo capability. Số candidate unsupported không đồng nghĩa số vị trí thiếu trong Top-K. FP-Growth cho score 2,63% candidate pairs, riêng model này có fallback. Tại K=5, 10, 20, tỷ lệ user cần fallback lần lượt 1/990 (0,10%), 6/990 (0,61%), 14/990 (1,41%), tương ứng 5/4.950 (0,10%), 26/9.900 (0,26%), 137/19.800 (0,69%) slot. NoRuleRate = 1/990 (0,10%) theo X01; fallback còn xảy ra khi có luật nhưng không đủ candidate supported. Ở K=20, catalog coverage tăng từ 5,52% lên 6,64% sau fallback. Chất lượng ranking báo cáo gồm cả danh sách thực trả sau fallback, do đó chưa định lượng được mức đóng góp riêng của POP fill đến hit hoặc NDCG.

## 4. Chi phí fit, recommend và tài nguyên đo được

| Model | Fit s (val) | RSS MiB (val) | GPU MiB (sample val) | Load s (test) | Recommend s (test) | Eval s (test) | Wall s (test) | RSS MiB (test) | Checkpoint MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| POP | 0.000 | 159.410 | — | 0.003 | 6.774 | 7.236 | 8.845 | 167.676 | 0.035 |
| ItemCF | 0.954 | 167.336 | — | 0.023 | 6.303 | 6.775 | 8.514 | 172.395 | 1.410 |
| UserCF | 3.086 | 168.609 | — | 0.032 | 9.304 | 9.768 | 11.557 | 174.133 | 2.532 |
| Content | 0.003 | 159.711 | — | 0.005 | 7.067 | 7.525 | 9.115 | 168.695 | 0.357 |
| FP-Growth | 8.081 | 207.648 | — | 0.497 | 3.789 | 4.247 | 6.427 | 185.672 | 2.960 |
| EASE | 2.684 | 372.219 | — | 0.142 | 7.560 | 8.083 | 10.064 | 363.422 | 102.313 |
| BPR-MF | 18.465 ± 0.706 | 1182.510 ± 0.258 | 131.000 ± 0.000 | 0.013 ± 0.001 | 6.357 ± 0.580 | 6.893 ± 0.578 | 8.609 ± 0.640 | 170.116 ± 0.563 | 2.048 ± 0.000 |
| LightGCN | 15.365 ± 0.111 | 1252.622 ± 0.292 | 211.000 ± 0.000 | 0.016 ± 0.001 | 7.179 ± 0.518 | 7.858 ± 0.390 | 9.976 ± 0.323 | 170.941 ± 0.763 | 2.044 ± 0.001 |

Fit time và peak RSS validation lấy từ manifest của chính checkpoint đã được freeze, gồm Content replay X01-C (0,003 s, 159,711 MiB). Peak RSS là đỉnh toàn tiến trình validation, gồm cả fit và evaluation. POP fit khoảng 0,000225 s, hiển thị 0,000 do làm tròn. Final test load, recommend, eval, wall và peak RSS lấy từ manifest/timing và X01-D journal. Recommend là tổng thời gian tạo ranking cho 990 user trong lượt E01, eval bao gồm recommend; wall còn gồm startup, load/verify và ghi artifacts. Không cộng các cột này để tính tổng. Checkpoint là tổng kích thước file trong thư mục checkpoint final test (MiB = 2²⁰ byte). Neural báo cáo mean ± sample SD, một số SD làm tròn bằng 0.

Điều kiện đo của X01: Windows 11, Intel64 Family 6 Model 186, Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1, một luồng OMP/OpenBLAS/MKL. BPR-MF/LightGCN fit trên RTX 4050 Laptop GPU, Torch 2.16.0+cu132, CUDA 13.2. Các model còn lại fit CPU. RSS không đồng nghĩa RAM riêng của model; VRAM trong bảng là đỉnh **lấy mẫu toàn device** từ `nvidia-smi` ở X01-B, có thể gồm CUDA context và tiến trình khác. Dấu — biểu thị không có số đo GPU tương ứng; final test `peak_vram_bytes=null` và latent scoring dùng NumPy CPU từ embedding đã lưu. Final test `fit_seconds=null` cho mọi model vì checkpoint đã khóa được dùng lại.

- ItemCF fit 0,954 s, UserCF 3,086 s. EASE fit CPU 2,684 s, ngắn hơn hai neural trong môi trường đã đo, nhưng checkpoint 102,313 MiB và peak RSS final test 363,422 MiB, lớn nhất trong tám model khi inference. Dense weight matrix là chi phí đặc trưng.
- BPR-MF fit trung bình 18,465 s và LightGCN 15,365 s. LightGCN dùng nhiều RSS validation hơn (1.252,622 so với 1.182,510 MiB) và VRAM lấy mẫu 211 so với 131 MiB. Dù có propagation, fit LightGCN ngắn hơn BPR-MF ở hai cấu hình đã chọn. Khác biệt về batch size, số epoch, learning rate và cách triển khai khiến số đo này chỉ áp dụng cho cấu hình và hardware benchmark. Checkpoint latent khoảng 2 MiB/model. RSS test của cả hai khoảng 170–171 MiB, thấp hơn RSS validation khi có training runtime.
- FP-Growth có recommend time thấp nhất (3,789 s) và wall test thấp nhất (6,427 s), nhưng load checkpoint lớn nhất về thời gian (0,497 s) và fit CPU 8,081 s. Score coverage thấp; chi phí và phạm vi score cần đọc cùng nhau. UserCF có recommend time dài nhất (9,304 s); LightGCN 7,179 s, BPR-MF 6,357 s. Những thời gian này là chạy full-ranking offline trên một cohort cố định, chưa đo latency online theo request, throughput đồng thời hay thời gian khi tăng kích thước dataset.

## 5. Phân tích cohort và item popularity

### User activity (final test)

Dùng raw user ID chỉ để ghép nội bộ `per_user.parquet` của đúng 12 final run với `train.activity["user_positive_count"]` trên train bundle D04 khớp fingerprint. Chọn ba ngưỡng mô tả 1–20, 21–100, >100 positive train trong X02. Các nhóm đều có số user đủ để thống kê mô tả (125, 406, 459), tổng 990, loại zero-positive theo protocol. Metric trung bình đều theo user trong từng nhóm tại K=10, sau đó mean qua ba seed cho neural. Không dùng nhãn held-out hay candidate ranking mới để tạo nhóm.

| Model | Train positive count | Users | Precision | Recall | NDCG | Novelty (bit) |
| --- | --- | --- | --- | --- | --- | --- |
| POP | 1-20 | 125 | 0.244800 | 0.050852 | 0.258653 | 7.951457 |
| POP | 21-100 | 406 | 0.190148 | 0.062362 | 0.211833 | 8.048328 |
| POP | >100 | 459 | 0.177342 | 0.050470 | 0.191194 | 8.362262 |
| ItemCF | 1-20 | 125 | 0.263200 | 0.051205 | 0.281844 | 8.363550 |
| ItemCF | 21-100 | 406 | 0.208621 | 0.064915 | 0.233456 | 8.356658 |
| ItemCF | >100 | 459 | 0.194553 | 0.055004 | 0.213529 | 8.627536 |
| UserCF | 1-20 | 125 | 0.272000 | 0.067787 | 0.286814 | 8.317082 |
| UserCF | 21-100 | 406 | 0.207143 | 0.071914 | 0.231106 | 8.479540 |
| UserCF | >100 | 459 | 0.206100 | 0.059567 | 0.227143 | 8.708278 |
| Content | 1-20 | 125 | 0.047200 | 0.007446 | 0.050968 | 12.848316 |
| Content | 21-100 | 406 | 0.024138 | 0.004598 | 0.025760 | 13.321704 |
| Content | >100 | 459 | 0.018954 | 0.003629 | 0.018839 | 13.783174 |
| FP-Growth | 1-20 | 125 | 0.260800 | 0.052273 | 0.275248 | 8.077465 |
| FP-Growth | 21-100 | 406 | 0.201724 | 0.058822 | 0.224677 | 8.181365 |
| FP-Growth | >100 | 459 | 0.180610 | 0.050640 | 0.198989 | 8.475159 |
| EASE | 1-20 | 125 | 0.245600 | 0.068897 | 0.275160 | 8.706748 |
| EASE | 21-100 | 406 | 0.205172 | 0.083895 | 0.232451 | 8.799852 |
| EASE | >100 | 459 | 0.217429 | 0.065105 | 0.239808 | 9.114910 |
| BPR-MF | 1-20 | 125 | 0.270133 | 0.060284 | 0.289661 | 8.338794 |
| BPR-MF | 21-100 | 406 | 0.210099 | 0.080449 | 0.238527 | 8.674476 |
| BPR-MF | >100 | 459 | 0.203123 | 0.058790 | 0.224628 | 9.187959 |
| LightGCN | 1-20 | 125 | 0.282933 | 0.071337 | 0.301035 | 8.330209 |
| LightGCN | 21-100 | 406 | 0.214860 | 0.081767 | 0.241604 | 8.502804 |
| LightGCN | >100 | 459 | 0.211619 | 0.061082 | 0.229812 | 8.946864 |

![NDCG@10 theo mức activity trong train](../reports/figures/x02_ml1m/03_activity.png)

**Hình 3.** Final test NDCG@10 theo ba nhóm số positive train, cùng tập user của từng nhóm trên tất cả model. Ngưỡng do X02 chọn cho mục đích mô tả; chưa đăng ký trước test hay kiểm định.

- Nhóm 1–20 positive (n=125) có NDCG@10 cao nhất trong từng model khi so với hai nhóm còn lại, kể cả POP và Content. LightGCN đạt 0,301035, BPR-MF 0,289661, UserCF 0,286814, còn POP 0,258653. EASE có Recall@10 0,068897, LightGCN 0,071337; Content chỉ 0,007446. FP-Growth 0,275248 NDCG, vượt POP trong nhóm ít lịch sử này nhưng kém LightGCN và có Recall 0,052273, gần POP 0,050852.
- Nhóm 21–100 (n=406) có LightGCN 0,241604 NDCG, cao nhất, BPR-MF 0,238527, ItemCF 0,233456, EASE 0,232451. EASE đạt Recall cao nhất 0,083895. Ở nhóm >100 (n=459), EASE dẫn đầu NDCG (0,239808) và Recall (0,065105), LightGCN 0,229812 NDCG, UserCF 0,227143, BPR-MF 0,224628. ItemCF nhỉnh hơn UserCF về NDCG nhóm 21–100, UserCF cao hơn ở hai nhóm còn lại.
- LightGCN hơn BPR-MF về NDCG trong cả ba nhóm; chênh lệch lớn nhất ở nhóm 1–20 (0,011374), so với 0,003077 và 0,005184 ở hai nhóm còn lại. Đây là evidence mô tả phù hợp với giả thuyết propagation hữu ích, chưa cô lập ảnh hưởng của propagation hay chứng minh hiệu quả đặc thù cho user sparse.
- Novelty có xu hướng cao hơn ở nhóm >100 so với 1–20 đối với tất cả model. Positive train count, prior observed (train+validation), candidate pool, phân bố độ phổ biến và số relevant của user có thể đồng biến. Kết quả nhóm ít lịch sử cao hơn cũng xảy ra với POP; chưa có cơ sở kết luận thêm lịch sử làm giảm ranking quality. Cohort được chọn theo điều kiện warm returning của D03, không đại diện cho user chưa có lịch sử.

### Item popularity và giới hạn evidence

Train catalog có 3.662 phim, 193 phim zero-positive và 463.021 positive pairs. Nhóm 367 phim có positive count cao nhất (làm tròn lên 10% catalog) chiếm 54,29% positive train, thể hiện phân bố lệch về head. Thông tin này lấy từ vector `item_positive_count` hiện có. Novelty trong bảng và Hình 2 dùng đúng vector train này theo công thức D015 đã áp dụng trong E01. Novelty thấp của POP/FP-Growth và của LightGCN so với BPR-MF phản ánh mức phổ biến train tương đối cao hơn của các phim được đề xuất.

`per_user.parquet` lưu `user_id`, `k`, precision, recall, ndcg và novelty. `metrics.json` lưu tổng hợp macro/diagnostics. Artifact X01 hiện có không lưu danh sách item ID được recommend/hit theo user, vì vậy không thể ghép recommendation và relevant theo popularity bucket để tính head/long-tail Recall, hit share, coverage theo item bin hay hiệu quả zero-positive item. Cũng không có fallback theo user để chia theo activity. Train popularity và novelty cung cấp evidence một phần; đánh giá cold-item và cold-user cần protocol riêng. Trong final test, 200/1.209 user partition có rating nhưng chưa có train rating; thêm 2 user thiếu positive train, 16 thiếu positive partition, 1 có toàn bộ positive item cold, còn 990 eligible. Có 33 item test chưa có train rating (theo cohort diagnostics). Đây là phạm vi và selection bias của warm cohort, chưa có số đo chất lượng cho các trường hợp bị loại.

## 6. Đối chiếu phương pháp và ablation

### ItemCF và UserCF

Cả hai dùng positive train nhị phân và binary cosine trên neighborhood, ItemCF tổng hợp quan hệ giữa phim, UserCF tìm user có lịch sử positive tương đồng rồi tổng hợp các phim mà họ thích. Cấu hình validation đã khóa cùng neighborhood size 100, ItemCF shrinkage=0, UserCF shrinkage=50, min_support=1. Vì shrinkage và neighborhood axis khác nhau, phép so sánh phản ánh hai cấu hình hoàn chỉnh. [ItemCF, R1](methods/itemcf.md), [UserCF](methods/usercf.md), [X01-C](x01_c_final_config.md).

Validation seed deterministic có ItemCF NDCG@10 0,144386 và UserCF 0,143772. Final test có UserCF 0,236302 so với ItemCF 0,230327, tăng 0,005976 điểm (2,59% tương đối). Recall@10 tăng từ 0,058589 lên 0,065668; coverage@10 tăng từ 6,72% lên 9,48%; novelty@10 từ 8,483 lên 8,565 bit. UserCF có score coverage khoảng 2,10 lần ItemCF, đều không cần fallback. ItemCF Precision@5 0,238990 hơi cao hơn UserCF 0,238384. Đổi lại UserCF fit lâu khoảng 3,24 lần, recommend lâu 1,48 lần và checkpoint lớn hơn (2,532 so với 1,410 MiB). Điều này phù hợp với việc khai thác neighborhood theo user mang lại tập ứng viên supported rộng hơn trong cấu hình đã đo, chưa chứng minh yếu tố loại neighborhood riêng lẻ tạo ra cải thiện.

### BPR-MF và LightGCN

BPR-MF tối ưu thứ tự positive–unobserved bằng loss −log σ(sᵤᵢ−sᵤⱼ) và regularization L2, score từ tích vô hướng user/item embedding. LightGCN sử dụng graph bipartite positive train, chuẩn hóa Â = D⁻¹ᐟ²AD⁻¹ᐟ², lan truyền E⁽ˡ⁺¹⁾ = ÂE⁽ˡ⁾ và lấy trung bình embedding qua lớp 0..L, dùng loss BPR. Nguồn công thức theo [Rendle et al. (2009), R2](methods/bpr.md) và [He et al. (2020), R4](methods/lightgcn.md), tham chiếu trong [bibliography](11_references.md).

Cùng dimension 64, seed 42/123/2026, train positives và protocol. BPR-MF chọn lr=0,001, reg=0,001, 20 epochs, batch=2.048; LightGCN chọn L=3, lr=0,005, reg=0,0001, 15 epochs, batch=8.192. Final test LightGCN có mean NDCG@10 hơn BPR-MF 0,005101 (2,14% tương đối), Precision@10 hơn 0,007509 và Recall@10 hơn 0,002999. LightGCN có coverage@10 thấp hơn 5,17 điểm phần trăm, novelty thấp hơn 0,183267 bit. Graph propagation và kết hợp nhiều hop có thể khai thác liên hệ cộng tác bậc cao hơn, đồng thời kết nối về các vùng graph tương tác nhiều có thể liên quan đến mức popularity cao hơn. Các kết quả quan sát phù hợp với cách giải thích này; cấu hình tối ưu riêng chưa cho phép quy toàn bộ chênh lệch cho propagation.

| Model | Seed | Validation | Final test |
| --- | --- | --- | --- |
| BPR-MF | 42 | 0.144823 | 0.240885 |
| BPR-MF | 123 | 0.137066 | 0.237498 |
| BPR-MF | 2026 | 0.143729 | 0.237236 |
| LightGCN | 42 | 0.151507 | 0.244109 |
| LightGCN | 123 | 0.148461 | 0.242951 |
| LightGCN | 2026 | 0.148864 | 0.243862 |

| Model | Validation mean ± SD | Final test mean ± SD |
| --- | --- | --- |
| BPR-MF | 0.141872 ± 0.004199 | 0.238540 ± 0.002035 |
| LightGCN | 0.149611 ± 0.001654 | 0.243641 ± 0.000610 |

LightGCN có NDCG@10 cao hơn BPR-MF ở cả ba seed trên validation và final test. Sample SD NDCG@10 test giảm từ 0,002035 của BPR-MF xuống 0,000610 của LightGCN; khoảng min–max BPR-MF 0,237236–0,240885, LightGCN 0,242951–0,244109. Validation SD tương ứng 0,004199 và 0,001654. Ba seed cho thấy độ biến thiên thấp hơn của LightGCN trong điều kiện đã chạy. Chưa có CI hoặc kiểm định và n=3 nhỏ; chênh lệch seed không đại diện cho bất định do sampling user hay split. Seed 42 được dùng chọn cấu hình trên validation, hai seed bổ sung dùng để mô tả stability; final test giữ đủ cả ba seed.

### Depth ablation trên validation

**Pilot lịch sử L=0/1/2/3** (trích [LightGCN method note](methods/lightgcn.md#so-sánh-số-lớp-trên-validation), CPU, seed 42, 15 epochs, dimension 64, lr=0,005, reg=0,0001, batch=8192). X01-B xác định nhóm pilot CPU có fingerprint `791dfbb4…` khác bundle benchmark chính, artifact gốc không còn. Giá trị làm tròn từ method note chỉ dùng mô tả xu hướng pilot.

| Layers | NDCG@10 | Recall@10 | Novelty@10 | Coverage@10 | Fit (s) |
| --- | --- | --- | --- | --- | --- |
| 0 (MF) | 0.1324 | 0.0621 | 9.1909 | 0.192 | 29 |
| 1 | 0.1467 | 0.0663 | 9.0196 | 0.155 | 129 |
| 2 | 0.1494 | 0.0671 | 8.8480 | 0.128 | 215 |
| 3 | 0.1515 | 0.0708 | 8.6935 | 0.106 | 281 |

**X01 validation chính thức** sử dụng bundle D03, RTX 4050 GPU, cùng seed 42, dimension/lr/reg/epochs/batch như pilot depth. L=2 là GPU pilot đã xác minh; L=1 và L=3 là search run X01-B. Cả ba có artifact gốc.

| Layers | NDCG@10 | Recall@10 | Novelty@10 | Coverage@10 | Fit s |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.146652 | 0.066260 | 9.019624 | 0.155106 | 12.010700 |
| 2 | 0.149367 | 0.067129 | 8.848029 | 0.127526 | 11.399311 |
| 3 | 0.151507 | 0.070794 | 8.693523 | 0.105953 | 15.423419 |

![Ablation validation và stability final test](../reports/figures/x02_ml1m/04_neural.png)

**Hình 4.** Trái là depth trên validation chính thức D03 ở seed 42 (L=1,2,3). Phải là NDCG@10 từng seed trên final test cho hai cấu hình freeze. Hai trục y zoom vào phạm vi quan sát khác nhau để đọc được chênh lệch nhỏ.

Trong X01 validation, tăng depth từ 1 đến 3 đi cùng NDCG tăng 0,004855 và Recall tăng 0,004534, coverage giảm 4,92 điểm phần trăm, novelty giảm 0,326101 bit. Fit GPU ở L=2 (11,399 s) hơi ngắn hơn L=1 (12,011 s) còn L=3 dài hơn (15,423 s); mỗi depth chỉ đo một run nên không kết luận timing monotonic. L=3 được chọn trước test theo NDCG@10 validation. Pilot CPU L=0 có NDCG 0,1324 và xu hướng tương tự theo depth, song thiếu artifact L=0 trên bundle chính. Pilot L=0 dùng lr/batch khác BPR-MF chính thức; không ghép L=0 vào đồ thị X01 chính thức. Chưa có depth ablation final test, chưa xác nhận độ ổn định qua seed cho L=1/2 hay hiệu quả với L>3.

### Vì sao EASE cạnh tranh với neural models

Theo [Steck (2019), R3](methods/ease.md), với X là ma trận positive train nhị phân, EASE tìm B để cực tiểu hóa ||X−XB||²_F + λ||B||²_F với diag(B)=0. Nghiệm từ P=(XᵀX+λI)⁻¹, Bᵢⱼ=−Pᵢⱼ/Pⱼⱼ khi i≠j, score xᵤB. Mỗi trọng số có thể mang dấu âm/dương và phản ánh quan hệ đồng xuất hiện có điều kiện theo toàn tập item, thay vì giới hạn trong top neighborhood hoặc bottleneck dimension 64. Đường chéo 0 hạn chế đường sao chép trực tiếp và λ regularize nghiệm. X01 chọn λ=1000 trên validation (NDCG@10 0,141315).

Trên ML-1M với 3.662 item và 463.021 positive train pairs, EASE sử dụng trực tiếp cấu trúc đồng xuất hiện trong XᵀX để học quan hệ cộng tác. Đây là cách giải thích phù hợp với EASE đạt NDCG@10 0,241255 chỉ sau LightGCN, cùng Recall@10/@20 cao nhất và novelty hơn hai neural. Nghiệm giải trực tiếp không có stochastic sampling trong fit, trong khi neural học embedding bằng tối ưu lặp và cấu hình cụ thể. Các giải thích thuộc cơ chế thuật toán và outcome quan sát; X01 không ablate regularization, signed weights hay embedding dimension trên test để chứng minh nguyên nhân. EASE lưu dense B float64, bộ nhớ O(I²), giải hệ dense có chi phí tính toán bậc ba theo I trong trường hợp tổng quát; checkpoint đo được ~102 MiB. Điều này giới hạn khả năng mở rộng catalog.

### Hạn chế Content genres và tín hiệu luật

Content dùng vector genre multi-hot 18 chiều cho phim, user profile là trung bình vector genre của positive train items, score cosine theo [method note Content](methods/content.md). Phim có cùng vector genre nhận score bằng nhau, tie-break raw movie ID tăng theo protocol. Biểu diễn coarse thiếu thông tin về plot, cast, đạo diễn, thời kỳ và các quan hệ đồng thích tinh tế; nhiều phim khác nhau về relevance có vector giống nhau. Kết quả thấp đồng thời score coverage 100%, fallback 0, novelty rất cao phù hợp với việc score rộng mà phân biệt relevance yếu. X01-C đã replay cấu hình genres và ghi nhận kiểm tra cosine, ranking/tie-breaking toy hiện có. Chưa đo ảnh hưởng của từng nguyên nhân, metadata mở rộng hoặc đối tượng cold-item riêng. Tham chiếu [Content-based Recommender Systems (R9)](11_references.md).

FP-Growth học frequent itemsets trên basket positive, sinh association rules theo support/confidence, cấu hình khóa min_support=0,05, min_confidence=0,3, max_len=3. Các luật có khả năng cung cấp căn cứ giải thích từ lịch sử của user, song candidate supported ít (2,63%) và danh sách có khuynh hướng phổ biến. Bằng chứng hiện có cho thấy tăng NDCG nhẹ so với POP, kể cả nhóm activity thấp, trong khi Recall@10 thấp hơn POP trên toàn cohort. Tham chiếu [FP-Growth method note và Han et al. (R5/R11)](methods/fpgrowth.md).

## 7. Trả lời research questions

| RQ theo đặc tả charter | Kết luận từ X01/X02 | Mức evidence / giới hạn |
| --- | --- | --- |
| RQ1. Các họ thuật toán khác nhau về ranking quality? | LightGCN cao nhất NDCG@10, EASE cao nhất NDCG@5/@20 và Recall@10/@20. Sáu model cá nhân hóa vượt POP ở NDCG@10; Content thấp nhất. | So sánh trên cùng 990 eligible user, K/split/candidate/fallback; chưa có suy luận thống kê. |
| RQ2. Graph propagation cải thiện so với MF? | LightGCN hơn BPR-MF 0,005101 NDCG@10 test, hơn ở cả ba seed và ba activity bin; depth 1→3 tăng NDCG trên validation chính thức. | Mô tả phù hợp giả thuyết, hyperparameter khác; depth 0 chỉ pilot fingerprint khác, depth chính thức một seed. |
| RQ3. Pattern và nội dung hỗ trợ gì khi ít dữ liệu? | FP-Growth nhỉnh hơn POP về NDCG ở nhóm 1–20 positive, coverage thấp và có fallback; Content score rộng, novelty cao nhưng relevance thấp cả nhóm này. | Warm ít lịch sử khác cold-start; thiếu prediction/hit theo item để đánh giá cold-item hoặc head/tail recall. |
| RQ4. Accuracy đánh đổi với novelty, coverage, cost? | BPR-MF phủ catalog rộng hơn LightGCN/EASE; EASE cân bằng NDCG, recall, novelty, fit time CPU nhưng ma trận dense lớn; FP-Growth inference nhanh, score support thấp. | Chi phí đo trên cấu hình/hardware X01 và 990 user offline; novelty chỉ là proxy độ phổ biến train. |
| RQ5. Khả năng mở rộng sang 20M? | 1M cho thấy EASE dùng checkpoint/RSS inference lớn, neural dùng nhiều RAM/VRAM khi fit nhưng checkpoint gọn; ItemCF fit nhanh trên CPU. Các quan sát giúp đánh giá ứng viên khi thực hiện stretch goal. | Chưa có 20M train/test. Tăng user/item/edge có thể thay đổi bottleneck, không có phép đo 20M để xếp hạng khả năng mở rộng. RQ5 còn mở theo scope có điều kiện. |

## 8. Tái lập phân tích và bàn giao báo cáo/slide

Nguồn sự thật là [X01 final results](x01_final_results.md), các file `artifacts/x01-d-20261223/summary.json`, `runs.jsonl`, `artifacts/x01-b-tv23-20261223/trials.jsonl`, 12 test directory và validation directory tương ứng được liệt kê trong X01, bundle train D04 hiện có. Script [x02_analysis.py](../scripts/x02_analysis.py) đọc những nguồn này và xuất bảng Markdown ra stdout cùng bốn PNG 200 dpi vào [reports/figures/x02_ml1m](../reports/figures/x02_ml1m/). Dùng lại môi trường đã có các dependency EDA/pipeline, từ root repo:

```powershell
$env:PYTHONIOENCODING = 'utf-8'
.venv/Scripts/python.exe scripts/x02_analysis.py
```

Kiểm tra X02 gồm manifest partition/fingerprint, hash validation manifest và test metrics/Parquet, đủ seed/run, đúng 990 user chung ở mỗi K, mean per-user khớp JSON, ghép train activity đủ 990 user. Script tổng hợp các file kết quả, không gọi evaluator/model scoring, không mở nhãn test hay fit/tuning. Chỉ số liệu tổng hợp được xuất vào báo cáo và các figure. Xem lại [quality gates](13_quality.md) cho review tài liệu và quy trình reviewer độc lập.

Đề xuất dùng Hình 1 cho slide kết quả ranking, Hình 2 cho trade-off, Hình 3 cho phân tích activity, Hình 4 cho RQ2. Bảng cost ở §4, bảng metric ba K ở §3 và bảng RQ ở §7 có thể dùng trực tiếp cho báo cáo hoặc chọn hàng phù hợp với thời lượng bảo vệ. Slide nên ghi rõ final test n=990, validation n=492, neural mean ba seed, mô tả thay vì suy luận thống kê. Bốn figure dùng chung cho report và slide, không tạo thêm bản trùng lặp.

**AI assistance / human verification.** AI tổng hợp artifact đã có, chọn ngưỡng activity mô tả, tính trade-off và tạo bảng/figure với script tái lập. Human reviewer cần đối chiếu bảng với X01, xác nhận diễn giải và giới hạn evidence trước khi đưa vào báo cáo cuối; chưa ghi nhận xác nhận độc lập cho X02. Phân tích item-level head/tail/cold, CI/significance và phép đo 20M còn thiếu evidence hoặc ngoài phạm vi X02. R01/W01 chưa thực hiện trong task này.

**X02 COMPLETED**
