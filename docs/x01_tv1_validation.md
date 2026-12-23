# X01-B · Kết quả validation TV1

23/12/2026 · TV1 · ML-1M `warm_topk_v1` · [Kế hoạch X01](x01_benchmark_plan.md)

## 1. Bundle và điều kiện chạy

- D04 `load_train_bundle`, `load_evaluation_bundle(..., "validation")` và E01 `resolve` đã xác nhận manifest. `processed_fingerprint` = `515f4540dd4f562784b410c8423befa2b8d0a2565d3a4790b35db1795a30cf9c`, khớp [D03](../reports/d03_ml1m_primary.json). Schema `ml1m-prepared-v1`, preprocessing `d03-v1`, mapping `sorted-raw-id-v1`.
- Train split fingerprint `9c660c3df74e284309999cbcfe3627bf32d7b472a9b612f28bd433a4cc190c3f`; 800.168 ratings, 5.400 user, 3.662 phim, 463.021 positive pairs. Cùng 492 user warm validation, 1.680.231 lượt ứng viên và 12.648 relevant pairs. Trong 1.134 user có event validation, loại 611 cold user và 31 user không có positive validation.
- Mốc main `9d1756c`. Checkout thực thi `923bb75e9da523691de029721ff32fa10bb83709` có **cùng Git tree** `f8481cd74ac8020bcf1952852732c70536ddf377` với main `9d1756c`. Giữ nguyên [D04](15_shared_data_contract.md), [evaluation](06_evaluation.md), K=5/10/20, full ranking và fallback; NDCG@10 chưa làm tròn để chọn cấu hình.
- CPU Windows 11, Intel64 Family 6 Model 186, Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.2, PyArrow 26.0.1, một luồng OMP/OpenBLAS/MKL cho các lượt mới. Source hash `9124e47639f8badd10bbc9fd7f554f78b0bcba2713927ec09b0e02f68ce59205`; lock SHA-256 `f99697ab29825ef7af1373501e032423fc2aba800b061a8842ab223a44017447`. Tất cả model TV1 deterministic, `seed=null`, `device=cpu`.

## 2. Cấu hình chọn và ngân sách

| Model/version | Cấu hình chọn | NDCG@10 | Run ID | Lượt tính ngân sách / trần 12 |
|---|---|---:|---|---:|
| POP v1 | `{}` | 0.12612360857863567 | `20261223T085023Z-f9de5ce303e2` | 2/12 (1 ô pilot + 1 replay) |
| ItemCF v2 | `neighborhood_size=100`, `shrinkage=0`, `block_size=256` | **0.1443862767331328** | `20261223T085058Z-bb19b00cd28a` | 9/12 |
| Content v1 | `features=["genres"]` | 0.01274126706521404 | `20261221T165727Z-932d651ef61b` | 1/12 (pilot) |
| UserCF v1 | `neighborhood_size=100`, `shrinkage=50`, `min_support=1`, `block_size=256` | 0.14377248622659972 | `20261223T085221Z-df730bd56809` | 9/12 |

POP replay vì kho artifact chính thức local thiếu run pilot. NDCG@10 mới 0.126123609 khớp số liệu đã công bố trong [E01](methods/e01.md) và pilot EASE/FP-Growth. Content giữ nguyên run Content-C vì `verify_validation` đạt, model config khớp E01 `resolve`, fingerprint và tập raw user IDs mỗi K khớp D04. Content vẫn dùng source/lock hash cũ, cần một lượt replay đúng cấu hình ở X01-C để tương thích E01 khi test. Lượt này đã có dự phòng trong kế hoạch.

19 lượt validation mới hoàn thành (1 POP, 9 ItemCF, 9 UserCF); 1 pilot Content tái sử dụng. Tổng ngân sách đã tính 21 lượt gồm pilot POP lịch sử. Không có trial lỗi. Các lượt mới (kể cả load/verify và kiểm tra evidence) mất **124,65 s** tuần tự, thấp hơn dự toán TV1. Không mở rộng search space sau 9 ô/model CF.

## 3. Tuning ItemCF và UserCF

N là `neighborhood_size`, λ là `shrinkage`. Giữ `block_size=256`, UserCF `min_support=1`. Thứ tự chạy default trước rồi tám ô còn lại. Fit/eval là thời gian E01 (giây), eval gồm recommendation. NDCG hiển thị 9 chữ số, đối chiếu chọn winner bằng số gốc trong `metrics.json`.

| Model | N | λ | Run ID | NDCG@10 | Fit (s) | Eval (s) |
|---|---:|---:|---|---:|---:|---:|
| ItemCF | 50 | 10 | `20261223T085029Z-d670b24e04ff` | 0.139687536 | 0.895 | 2.415 |
| ItemCF | 20 | 0 | `20261223T085034Z-311582bd5499` | 0.134918749 | 0.940 | 2.006 |
| ItemCF | 20 | 10 | `20261223T085038Z-f1c31a035310` | 0.139104414 | 1.037 | 2.186 |
| ItemCF | 20 | 50 | `20261223T085043Z-8728c7783c77` | 0.142729567 | 0.997 | 2.095 |
| ItemCF | 50 | 0 | `20261223T085048Z-f60600c30cd8` | 0.137760254 | 1.004 | 2.739 |
| ItemCF | 50 | 50 | `20261223T085053Z-31d8a9fe4ada` | 0.141159908 | 1.013 | 2.799 |
| **ItemCF** | **100** | **0** | `20261223T085058Z-bb19b00cd28a` | **0.144386277** | 0.954 | 3.404 |
| ItemCF | 100 | 10 | `20261223T085105Z-969106f67359` | 0.143204496 | 0.960 | 3.451 |
| ItemCF | 100 | 50 | `20261223T085111Z-cb164884679d` | 0.140896448 | 0.954 | 3.320 |
| UserCF | 50 | 10 | `20261223T085118Z-dc596a7d09f7` | 0.141134739 | 2.915 | 3.359 |
| UserCF | 20 | 0 | `20261223T085127Z-f7d5f6b14112` | 0.123885722 | 3.029 | 2.332 |
| UserCF | 20 | 10 | `20261223T085134Z-1b468c5a99ef` | 0.132701913 | 3.116 | 2.616 |
| UserCF | 20 | 50 | `20261223T085141Z-47a73f4b97fe` | 0.129830987 | 2.927 | 2.903 |
| UserCF | 50 | 0 | `20261223T085148Z-85edf0e55d2a` | 0.136289161 | 2.980 | 2.895 |
| UserCF | 50 | 50 | `20261223T085156Z-1e2528d5167c` | 0.138562502 | 3.030 | 3.654 |
| UserCF | 100 | 0 | `20261223T085204Z-fe9add85332d` | 0.138818031 | 3.023 | 3.644 |
| UserCF | 100 | 10 | `20261223T085212Z-3946c83bd32f` | 0.143734014 | 2.878 | 4.254 |
| **UserCF** | **100** | **50** | `20261223T085221Z-df730bd56809` | **0.143772486** | 3.086 | 4.661 |

Không có hòa tuyệt đối ở vị trí tốt nhất. UserCF N=100, λ=50 thắng λ=10 với chênh lệch NDCG@10 chỉ khoảng 0,00003847; vẫn chọn theo tiêu chí đã duyệt.

## 4. Tổng hợp validation của bốn cấu hình chọn

Macro metrics đầy đủ các K, coverage catalog là tỷ lệ (0–1), bằng nhau trước/sau fallback trong cả 12 dòng. Novelty tính bằng bit (α=1).

| Model | K | Precision | Recall | NDCG | Novelty | Catalog coverage |
|---|---:|---:|---:|---:|---:|---:|
| POP | 5 | 0.122358 | 0.027832 | 0.130589 | 8.040860 | 0.022392 |
| POP | 10 | 0.113618 | 0.047749 | 0.126124 | 8.187647 | 0.033042 |
| POP | 20 | 0.097663 | 0.084029 | 0.123436 | 8.391963 | 0.050246 |
| ItemCF | 5 | 0.142276 | 0.032511 | 0.150041 | 8.365746 | 0.034681 |
| ItemCF | 10 | 0.128862 | 0.058328 | 0.144386 | 8.484167 | 0.052430 |
| ItemCF | 20 | 0.107215 | 0.089415 | 0.136698 | 8.645656 | 0.079192 |
| Content | 5 | 0.011789 | 0.002430 | 0.013075 | 13.377985 | 0.078646 |
| Content | 10 | 0.010772 | 0.006066 | 0.012741 | 13.600307 | 0.133534 |
| Content | 20 | 0.011687 | 0.010191 | 0.014284 | 13.458876 | 0.204806 |
| UserCF | 5 | 0.139024 | 0.032570 | 0.148931 | 8.435737 | 0.051611 |
| UserCF | 10 | 0.125813 | 0.060217 | 0.143772 | 8.559474 | 0.077553 |
| UserCF | 20 | 0.109350 | 0.100800 | 0.141615 | 8.744049 | 0.104588 |

| Model | Candidate score coverage | Unsupported candidates | Fallback users / slots (mọi K) | Fit (s) | Recommend (s) | Eval (s) | Peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| POP | 1.000000 | 0 | 0 / 0 | 0.000225 | 2.992 | 3.221 | 159.41 |
| ItemCF | 0.323339 | 1.136.946 | 0 / 0 | 0.954 | 3.160 | 3.404 | 167.34 |
| Content | 1.000000 | 0 | 0 / 0 | 0.003878 | 10.087 | 11.208 | 157.19 |
| UserCF | 0.648484 | 590.628 | 0 / 0 | 3.086 | 4.432 | 4.661 | 168.61 |

ItemCF và UserCF tăng NDCG@10 so POP khoảng 14,48% và 13,99% tương đối. ItemCF dẫn UserCF 0,000614 trên metric chính; UserCF có Recall@10/20, NDCG@20, coverage và novelty cao hơn. Với cấu hình chọn, cả hai đều đủ ứng viên supported cho Top-20 của 492 user. Content có coverage/novelty cao nhưng NDCG thấp, phù hợp với hạn chế profile genres trong [method note](methods/content.md). Chênh lệch trên là mô tả của validation warm cohort đã dùng để chọn tham số, chưa kiểm định ý nghĩa thống kê. Thời gian Content lấy từ pilot lịch sử trên môi trường trước đó.

## 5. Evidence bàn giao X01-C

Tất cả run có `config.json` (tham số hiệu lực, data identity, protocol, seed), `metrics.json` (toàn bộ metrics/diagnostics theo K, cohort), `manifest.json` (run ID, environment, timing và hashes), `logs/timing.json`, checkpoint và `per_user.parquet` dưới `artifacts/ml1m/warm_topk_v1/<model>/<run_id>/`. Giữ dữ liệu chi tiết ở local. Bảng trên ghi đủ run ID để truy cập mọi trial.

| Model | Selected experiment hash | Tương thích source/lock/môi trường chạy mới |
|---|---|---|
| POP | `5cf24a1f8a37eb030750f40ebc14b2768ed129e2b60eaae5137415665bf7ee92` | Khớp |
| ItemCF | `1965e667679cea85f0f714bde587cf99092eb0ff4ff29447a5c46a25f33225c1` | Khớp |
| Content | `38b3dd43cf5a34f1db764dfe7c91808c4a178090876c3c4697475e93163577e5` | Replay dự phòng ở X01-C |
| UserCF | `ab89a7f08642b263eb552294bf1a9db956d02c50916c9c5a903239886a3a9713` | Khớp |

Từng lượt mới đã chạy `runner.verify_validation`, đối chiếu `config.json` với params trial, xác nhận fingerprint và tập raw ID trong Parquet tại mỗi K đúng 492 `eligible_user_ids` (R04). Content được kiểm tra tương tự. Tái lập khi được duyệt bằng cách đặt model JSON theo `config.json` của run và gọi E01 từ repo root:

```powershell
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
.venv/Scripts/python.exe -m movie_rec.evaluation data/processed/ml1m/warm_topk_v1 --model itemcf
```

Config gốc được phục hồi sau tuning; checkout giữ nguyên source, dependency lock, evaluator, pipeline và protocol. Không phát hiện vấn đề correctness hoặc công bằng cần sửa. AI thực thi E01 validation theo lưới đã duyệt, kiểm tra evidence và tổng hợp. Reviewer TV2/TV3 xác nhận công thức/diễn giải và PM duyệt lựa chọn ở X01-C theo roadmap. Chưa freeze, chưa mở test.

**TV1 VALIDATION RESULTS READY**
