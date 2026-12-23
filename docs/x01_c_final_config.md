# X01-C · Cấu hình cuối cùng trình PM duyệt

23/12/2026 · ML-1M · [Kế hoạch benchmark](x01_benchmark_plan.md) · [Validation TV1](x01_tv1_validation.md) · [Validation tám model](x01_b_validation.md)

## 1. Quyết định

Giữ nguyên tám cấu hình thắng cuộc của X01-B, chọn theo validation NDCG@10 chưa làm tròn, seed 42 đối với model neural. BPR-MF và LightGCN giữ cả ba seed 42, 123, 2026 với cùng hyperparameters đã chọn. Tuning kết thúc.

Danh sách trình duyệt gồm **12 validation run** (6 deterministic + 2 neural × 3 seed). Con số 10 trong X01-A là lỗi đếm; số model, seed, lựa chọn hyperparameters và protocol đã duyệt đều được áp dụng như cũ. PM cần duyệt đủ 12 run trong danh sách này.

## 2. Final config của tám model

Các trường `id`, `status` và `params` của model lấy nguyên văn đối tượng `model` trong `config.json` của run tương ứng. Cả tám model có `status="proposed_pilot_defaults"` theo artifact. Với sáu model deterministic, resolved config có `seed=null`, `device="cpu"` và không thêm hai trường này vào params.

| Model ID / version | Params cuối cùng (seed neural theo danh sách run bên dưới) | NDCG@10 seed 42 / deterministic |
|---|---|---:|
| `pop` v1 | `{}` | 0.12612360857863567 |
| `itemcf` v2 | `{"neighborhood_size":100,"shrinkage":0,"block_size":256}` | 0.1443862767331328 |
| `content` v1 | `{"features":["genres"]}` | 0.01274126706521404 |
| `usercf` v1 | `{"neighborhood_size":100,"shrinkage":50,"min_support":1,"block_size":256}` | 0.14377248622659972 |
| `fpgrowth` v2 | `{"min_support":0.05,"min_confidence":0.3,"max_len":3}` | 0.13274078683204021 |
| `ease` v1 | `{"lambda":1000}` | 0.14131499911413622 |
| `bpr` v1 | `{"embedding_dim":64,"lr":0.001,"reg":0.001,"epochs":20,"batch_size":2048,"seed":42,"device":"cuda"}` | 0.14482344248747572 |
| `lightgcn` v1 | `{"embedding_dim":64,"layers":3,"lr":0.005,"reg":0.0001,"epochs":15,"batch_size":8192,"seed":42,"device":"cuda"}` | 0.15150680824197565 |

## 3. Danh sách validation run cần PM duyệt

Đường dẫn mỗi run là `artifacts/ml1m/warm_topk_v1/<model>/<run_id>/`. `config.json` của từng run chứa đầy đủ resolved config, seed, device, data identity và protocol. Run của seed 123 và 2026 khác seed 42 đúng trường seed trong cấu hình model.

| Model | Seed | Validation run ID | NDCG@10 | Evidence / môi trường |
|---|---:|---|---:|---|
| pop | null | `20261223T085023Z-f9de5ce303e2` | 0.12612360857863567 | PASS |
| itemcf | null | `20261223T085058Z-bb19b00cd28a` | 0.1443862767331328 | PASS |
| content | null | `20261223T090833Z-791a1e0fd728` | 0.01274126706521404 | PASS, replay X01-C |
| usercf | null | `20261223T085221Z-df730bd56809` | 0.14377248622659972 | PASS |
| fpgrowth | null | `20261223T090030Z-0e66b6016ba3` | 0.13274078683204021 | PASS |
| ease | null | `20261223T090045Z-7cb6966c29ab` | 0.14131499911413622 | PASS |
| bpr | 42 | `20261223T090157Z-a22845154fdb` | 0.14482344248747572 | PASS |
| bpr | 123 | `20261223T090220Z-5eaca86fa0b5` | 0.137065529649502 | PASS |
| bpr | 2026 | `20261223T090245Z-4e141ed47b5a` | 0.143728522436174 | PASS |
| lightgcn | 42 | `20261223T090324Z-d4ecff16d4f2` | 0.15150680824197565 | PASS |
| lightgcn | 123 | `20261223T090345Z-2f2e39cc3c19` | 0.14846098247552772 | PASS |
| lightgcn | 2026 | `20261223T090406Z-6713ec27be07` | 0.14886393848791635 | PASS |

| Model / seed | Experiment hash | Resolved config hash |
|---|---|---|
| pop / null | `5cf24a1f8a37eb030750f40ebc14b2768ed129e2b60eaae5137415665bf7ee92` | `cb4cb7b779890aa087a636f2af49b9ea03cf79a2550898f14773c2a4717439a1` |
| itemcf / null | `1965e667679cea85f0f714bde587cf99092eb0ff4ff29447a5c46a25f33225c1` | `875d93583eae7c886fcec3fb2eb2be6b57a32dd4d2a1e61cf9f41bb2ac55f96f` |
| content / null | `38b3dd43cf5a34f1db764dfe7c91808c4a178090876c3c4697475e93163577e5` | `b26b84841ea9a75af1c630428224a9bb8301c992e2f8b78f73de334ef9f0b092` |
| usercf / null | `ab89a7f08642b263eb552294bf1a9db956d02c50916c9c5a903239886a3a9713` | `fdf66925c3e1f808a996503baa850cf6f63f762d09322eb2f377923b4ccf8d2b` |
| fpgrowth / null | `1c72194b3197bd63b9804e788b090d9df20a517e1d951ac2896be90f045030e9` | `a01b3fd85b22c3cba5e6512dc175190aed4b840607499726a036e132ccc4e3d0` |
| ease / null | `d061ec0739d374590e8a29cea7996bc4a84830135bc60d3a0e72f77f27d6ea4a` | `d83a3baabe7e1b727780fde9211ae1eb549adc9a1b6448e52541a1d361b35187` |
| bpr / 42 | `4864682744c906965ff2e239916d17e088a128f6dbabaf467fa49a8233e78d87` | `c6002bc586f72f6da2e0c530a3e83409c3ae5f3c669d970eeadd92537f9ce669` |
| bpr / 123 | `85d1c40d4f7df0cd5e587bf7be70ec4686e1ff3f24bd83dcfbb7c5a408cabcff` | `53920a3f022d48e1456e12f76d120f203bf6de2a8a2db4ded184409d0426dd30` |
| bpr / 2026 | `ba4fccfb51dd8706a5ddc479c52c651b4421a852f6a5ecdcac8b3f8134ebf4c4` | `6bf15dac008df8804c3032001d23c9b16c5eb18c80aa1d90b13292daead81b92` |
| lightgcn / 42 | `71e8c993232c5ec774ca96923e0905ecf8e319896bb15420f8f748a88ea00a7a` | `43ae55dbca1ef691496973628a60aa8991f28530027eda73e7fca0c91a82d87d` |
| lightgcn / 123 | `5d476ed89064df9ab0b91c38fd27295572a80cc8165540f1adb34c508ea8e04c` | `2e4570433ab53755a72e8ba8f7da71e803b7bf4df83477c794e3a3944f62f859` |
| lightgcn / 2026 | `a95b0326908955d7cff156098304f0454645f89ef819e79743fcaa4ef2585317` | `41f557dd74c02f19bbd5a7a3466e0b6733f7e052e74d80ae3cbca80bd7b5fff4` |

## 4. Validation NDCG@10 trên ba seed

Mean và sample standard deviation (mẫu số n−1) tính từ giá trị gốc trong `metrics.json`.

| Model | Seed 42 | Seed 123 | Seed 2026 | Mean | Sample SD |
|---|---:|---:|---:|---:|---:|
| BPR-MF | 0.144823442 | 0.137065530 | 0.143728522 | 0.141872498 | 0.004198800 |
| LightGCN | 0.151506808 | 0.148460982 | 0.148863938 | 0.149610576 | 0.001654498 |

Seed 42 dùng quyết định hyperparameters ở X01-B. Mean/SD mô tả độ biến thiên theo seed trên cùng validation cohort, giữ cả ba run mỗi model neural.

## 5. Content replay và kiểm tra nhanh

Run cũ `20261221T165727Z-932d651ef61b` đạt `verify_validation` nhưng source hash `ae3a8de89ea01cd89f1993f3fa4b71a5d2f820222d8d23259df1a6b07ae2f883` và lock hash `0dcd57065f1f7691f7a9264f7ffaac7fd4ca98adb3d2536517c2ac7a4df13524` khác môi trường hiện tại, nên cần replay theo E01.

Chạy đúng một lượt validation bằng E01 CLI nguyên bản từ repo root, với cấu hình hiện tại chỉ dùng genres.

```powershell
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
.venv/Scripts/python.exe -m movie_rec.evaluation data/processed/ml1m/warm_topk_v1 --model content
```

- Run mới `20261223T090833Z-791a1e0fd728` hoàn tất, fit 0.002925 s, recommend 3.686505 s, eval 3.920411 s.
- Cùng NDCG@10 = 0.01274126706521404, toàn bộ `by_k` (macro metrics và diagnostics) và từng dòng `per_user.parquet` khớp chính xác pilot. Config hash và experiment hash giữ nguyên, source/lock hiện tại đều khớp.
- Nạp checkpoint mới và lấy ba user validation theo số positive train tăng dần (thấp nhất, giữa, cao nhất). Tự tính mean genre profile từ positive basket, cosine với toàn bộ candidate; đối chiếu score hữu hạn trong [0,1], candidate là catalog train trừ mọi rating train, kể cả rating thấp. Dựng Top-20 độc lập theo score giảm và raw item ID tăng khi hòa, đối chiếu với E01.

| Positive train | Rating train bị loại (trong đó rating thấp) | Candidates / supported | Zero-positive candidates | Sai số cosine tuyệt đối lớn nhất | Cặp kề đồng điểm trong Top-20 | Top-20 / fallback |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 4 (3) | 3658 / 3658 | 193 | 0 | 19 | khớp / 0 |
| 103 | 129 (26) | 3533 / 3533 | 193 | 3.33e-16 | 14 | khớp / 0 |
| 1209 | 1407 (198) | 2255 / 2255 | 193 | 1.11e-16 | 15 | khớp / 0 |

Các test toy hiện có `tests/unit/test_content.py` và `tests/unit/test_ranking.py` đạt 12/12 (0.75 s; cảnh báo ghi cache pytest do quyền filesystem). Content dùng cosine giữa vector genre phim và profile trung bình positive train như [method note](methods/content.md). Nhiều phim cùng genre có score bằng nhau; điểm NDCG thấp phù hợp với hạn chế biểu diễn này. Chấp nhận kết quả đo trên cohort validation và giữ cấu hình genres. Không phát hiện lỗi score, filtering hay tie-breaking cần sửa.

## 6. Xác minh tương thích E01 trước freeze

**Dữ liệu và protocol chung**

- Shared bundle `data/processed/ml1m/warm_topk_v1`, dataset `ml1m`, protocol `warm_topk_v1`, processed fingerprint `515f4540dd4f562784b410c8423befa2b8d0a2565d3a4790b35db1795a30cf9c`, train split fingerprint `9c660c3df74e284309999cbcfe3627bf32d7b472a9b612f28bd433a4cc190c3f`.
- Dùng loader D04 train/validation và resolve của E01. Protocol global temporal 80/10/10, cutoffs UTC 975768738/978133414, tie về partition trước, positive ≥4, train-only, full ranking, loại prior-rated, K=5/10/20, novelty alpha=1.
- Mỗi run có đúng cohort 492 user, 1.680.231 candidate scores, 12.648 relevant pairs. Tập raw user ID từng K trong Parquet khớp chính xác D04 validation (1.476 dòng mỗi run). R04 đạt.

**Môi trường tương thích**

- Checkout `923bb75e9da523691de029721ff32fa10bb83709`, cùng Git tree với mốc main `9d1756c`.
- Source hash `9124e47639f8badd10bbc9fd7f554f78b0bcba2713927ec09b0e02f68ce59205`.
- Lock SHA-256 `f99697ab29825ef7af1373501e032423fc2aba800b061a8842ab223a44017447`.
- Windows 11, Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.2, PyArrow 26.0.1. OMP/OpenBLAS/MKL một luồng. CPU và môi trường CUDA có cùng bốn package, source hash, lock hash và phiên bản Python mà E01 kiểm tra.
- GPU xác nhận lại RTX 4050 Laptop GPU 6141 MiB, driver 621.47, Torch 2.16.0+cu132, CUDA 13.2. Dùng đúng wheel/runtime local từ X01-B như [GPU setup](methods/bpr.md). E01 `environment()` ghi bốn package trên; thông tin Torch/CUDA lưu riêng theo experiment note.

**Kết quả kiểm tra**

- 12/12 run đã gọi `runner.verify_validation` và đạt kiểm tra file inventory, manifest, config/experiment hash, checkpoint metadata, metric macro, timing và dữ liệu Parquet theo E01.
- 12/12 run khớp ID, version, toàn bộ params, seed, device, resolved config và canonical config hash khi đặt tạm đúng đối tượng `model` của run trong `configs/models/<id>.json` để gọi `runner.resolve`. File cấu hình gốc được phục hồi nguyên byte.
- 12/12 run khớp các trường `source_hash`, `lock_hash`, `packages`, `python` của `verify_frozen` với môi trường test dự kiến hiện tại. 12 experiment hash phân biệt; mọi run chưa có frozen.json và chưa có thư mục test theo experiment hash tương ứng.
- Chỉ Content thiếu tương thích trước replay. 11 run còn lại dùng trực tiếp evidence X01-B, không replay.

Kết quả xác minh tổng hợp và config đầy đủ lưu local tại `artifacts/x01-c-20261223/final_verification.json`; evidence gốc nằm trong từng thư mục run. Theo R03, sau PM duyệt, dùng một kho artifact và shared bundle này. Ở bước final test, khôi phục chính xác đối tượng `model` từ `config.json` của từng run, bao gồm status, params, seed/device, giữ đúng môi trường. Freeze và kiểm tra khóa thực tế thuộc bước được PM cho phép sau báo cáo này.

## 7. Ngân sách trial thực tế

| Model | Pilot lịch sử tính budget | Validation mới X01-B | Replay X01-C | Tổng / trần kế hoạch |
|---|---:|---:|---:|---:|
| POP | 1 | 1 | 0 | 2/2 |
| ItemCF | 0 | 9 | 0 | 9/9 |
| Content | 1 | 0 | 1 | 2/2 |
| UserCF | 0 | 9 | 0 | 9/9 |
| FP-Growth | 1 | 6 | 0 | 7/10 |
| EASE | 1 | 2 | 0 | 3/4 |
| BPR-MF | 5 | 5 | 0 | 10/12 |
| LightGCN | 6 | 4 | 0 | 10/12 |
| **Tổng** | **15** | **36** | **1** | **52/60** |

Tính 9 pilot CPU khác fingerprint vào budget như X01-A, cùng 6 pilot D03. Tổng 37/45 validation mới, bao gồm một replay Content ở X01-C. Lượt kiểm tra bị sandbox từ chối đọc manifest trước fit được chạy lại với quyền local và không phát sinh trial. Không có trial lỗi, không dùng các ô tùy chọn còn lại, không mở rộng search space.

## 8. Bàn giao

AI thực hiện kiểm tra theo [E01/R03/R04](methods/e01.md), replay Content, đối chiếu công thức cosine và ranking trên mẫu validation, tổng hợp cấu hình, run ID, hash và số liệu từ artifact thực. Reviewer TV1/TV2/TV3 cần xác nhận evidence và PM duyệt danh sách 12 run. Giữ nguyên source, uv.lock, cấu hình gốc, protocol và evidence X01-B. Chưa freeze và chưa mở test. Final test vẫn chờ PM phê duyệt.

**READY FOR FINAL CONFIG APPROVAL**
