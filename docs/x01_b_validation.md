# X01-B · Tổng hợp validation tám model

23/12/2026 · ML-1M · [Kế hoạch X01](x01_benchmark_plan.md) · [Evidence TV1](x01_tv1_validation.md)

## 1. Điều kiện chạy

- D04 loader và E01 resolve xác minh bundle local `data/processed/ml1m/warm_topk_v1`. Processed fingerprint `515f4540dd4f562784b410c8423befa2b8d0a2565d3a4790b35db1795a30cf9c`, train split fingerprint `9c660c3df74e284309999cbcfe3627bf32d7b472a9b612f28bd433a4cc190c3f`. Cùng 800.168 rating train, 5.400 user, 3.662 phim, 463.021 positive pairs, 492 eligible user validation, 1.680.231 lượt ứng viên và 12.648 relevant pairs.
- Checkout `923bb75e9da523691de029721ff32fa10bb83709`, cùng Git tree `f8481cd74ac8020bcf1952852732c70536ddf377` với main `9d1756c`. Source hash `9124e47639f8badd10bbc9fd7f554f78b0bcba2713927ec09b0e02f68ce59205`, lock SHA-256 `f99697ab29825ef7af1373501e032423fc2aba800b061a8842ab223a44017447`.
- E01 CLI chạy tuần tự, Python 3.12.16, Windows 11, NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.2, PyArrow 26.0.1; OMP/OpenBLAS/MKL một luồng. CPU cho FP-Growth và EASE; RTX 4050 Laptop GPU 6141 MiB, driver 621.47, Torch 2.16.0+cu132, CUDA 13.2 cho BPR-MF/LightGCN. Kiểm tra dense matmul và sparse CSR backward đạt. Dùng lại CUDA wheel/runtime trong thư mục tạm từ pilot TV3, như [GPU setup](methods/bpr.md).
- Giữ nguyên temporal 80/10/10, train-only, candidate toàn catalog train loại mọi prior rating, K=5/10/20, novelty alpha=1, ranking/fallback E01. Chọn NDCG@10 chưa làm tròn (seed 42 cho neural). Chạy seed 123 và 2026 cùng hyperparameters đã chọn.

## 2. Trial của TV2/TV3

Pilot CPU khác fingerprint `791dfbb4…` (4 BPR-MF, 5 LightGCN) chỉ dùng định hướng và tính ngân sách. Xem [BPR](methods/bpr.md) và [LightGCN](methods/lightgcn.md) cho cấu hình/metric lịch sử; run ID và artifact gốc không còn. Hai pilot GPU cùng D03 được verify_validation và đối chiếu cohort, config, protocol. Pilot FP-Growth/EASE cùng D03 có evidence method notes, thiếu artifact local gốc; NDCG hiển thị đã làm tròn sáu chữ số. Dùng evidence này so sánh, nếu pilot thắng thì replay trước khi quyết định. Tất cả lượt mới có metric gốc trong artifact.

| Model | Vai trò | Params | Seed | Run ID | NDCG@10 | Fit (s) | Eval (s) | Wall (s) |
|---|---|---|---|---|---|---|---|---|
| FP-Growth | pilot tài liệu | min_support=0.05, min_confidence=0.3, max_len=2 | null | `20261222T045832Z-55336dd34843` | 0.125856 | 2.726 | 2.274 | — |
| EASE | pilot tài liệu | lambda=500 | null | `20261222T124932Z-0daa97274e2c` | 0.136307 | 1.607 | 6.214 | — |
| FP-Growth | search | min_support=0.05, min_confidence=0.5, max_len=2 | null | `20261223T085952Z-e696b54c6c08` | 0.12576479607183044 | 1.673 | 1.571 | 4.575 |
| FP-Growth | search | min_support=0.02, min_confidence=0.3, max_len=2 | null | `20261223T085958Z-3f96b64d29cb` | 0.12682966701074203 | 2.924 | 1.777 | 6.070 |
| FP-Growth | search | min_support=0.02, min_confidence=0.5, max_len=2 | null | `20261223T090004Z-2e0d7558dfa5` | 0.12698449642253007 | 3.256 | 1.462 | 6.141 |
| FP-Growth | search | min_support=0.01, min_confidence=0.3, max_len=2 | null | `20261223T090011Z-9be3223716ee` | 0.13046267475323492 | 3.703 | 2.071 | 7.249 |
| FP-Growth | search | min_support=0.01, min_confidence=0.5, max_len=2 | null | `20261223T090019Z-69d4477b0bd8` | 0.130617504165023 | 4.286 | 1.498 | 7.155 |
| FP-Growth | search | min_support=0.05, min_confidence=0.3, max_len=3 | null | `20261223T090030Z-0e66b6016ba3` | 0.13274078683204021 | 8.081 | 2.664 | 12.175 |
| EASE | search | lambda=100 | null | `20261223T090036Z-198f09a0f750` | 0.12861389155085243 | 2.619 | 3.837 | 8.053 |
| EASE | search | lambda=1000 | null | `20261223T090045Z-7cb6966c29ab` | 0.14131499911413622 | 2.684 | 3.849 | 7.986 |
| BPR-MF | pilot | embedding_dim=64, lr=0.001, reg=0.0001, epochs=20, batch_size=2048, seed=42, device="cuda" | 42 | `20261223T082910Z-0d17fc7df95c` | 0.14353528311802288 | 22.060 | 3.131 | — |
| BPR-MF | search | embedding_dim=64, lr=0.001, reg=0.0001, epochs=10, batch_size=2048, seed=42, device="cuda" | 42 | `20261223T090102Z-0b905f2c185c` | 0.13433402693459237 | 12.029 | 2.895 | 17.162 |
| BPR-MF | search | embedding_dim=64, lr=0.001, reg=0.0001, epochs=30, batch_size=2048, seed=42, device="cuda" | 42 | `20261223T090133Z-bad13ebb4a5d` | 0.14055322551170024 | 26.099 | 2.906 | 31.476 |
| BPR-MF | search | embedding_dim=64, lr=0.001, reg=0.001, epochs=20, batch_size=2048, seed=42, device="cuda" | 42 | `20261223T090157Z-a22845154fdb` | 0.14482344248747572 | 18.276 | 2.890 | 23.543 |
| BPR-MF | additional_seed | embedding_dim=64, lr=0.001, reg=0.001, epochs=20, batch_size=2048, seed=123, device="cuda" | 123 | `20261223T090220Z-5eaca86fa0b5` | 0.137065529649502 | 17.872 | 2.924 | 23.086 |
| BPR-MF | additional_seed | embedding_dim=64, lr=0.001, reg=0.001, epochs=20, batch_size=2048, seed=2026, device="cuda" | 2026 | `20261223T090245Z-4e141ed47b5a` | 0.143728522436174 | 19.246 | 2.882 | 24.453 |
| LightGCN | pilot | embedding_dim=64, layers=2, lr=0.005, reg=0.0001, epochs=15, batch_size=8192, seed=42, device="cuda" | 42 | `20261223T082930Z-e53551dbc970` | 0.14936685452458684 | 11.399 | 3.027 | — |
| LightGCN | search | embedding_dim=64, layers=1, lr=0.005, reg=0.0001, epochs=15, batch_size=8192, seed=42, device="cuda" | 42 | `20261223T090302Z-44e99a408980` | 0.14665152786865412 | 12.011 | 3.132 | 18.225 |
| LightGCN | search | embedding_dim=64, layers=3, lr=0.005, reg=0.0001, epochs=15, batch_size=8192, seed=42, device="cuda" | 42 | `20261223T090324Z-d4ecff16d4f2` | 0.15150680824197565 | 15.423 | 3.145 | 21.364 |
| LightGCN | additional_seed | embedding_dim=64, layers=3, lr=0.005, reg=0.0001, epochs=15, batch_size=8192, seed=123, device="cuda" | 123 | `20261223T090345Z-2f2e39cc3c19` | 0.14846098247552772 | 15.435 | 3.105 | 21.390 |
| LightGCN | additional_seed | embedding_dim=64, layers=3, lr=0.005, reg=0.0001, epochs=15, batch_size=8192, seed=2026, device="cuda" | 2026 | `20261223T090406Z-6713ec27be07` | 0.14886393848791635 | 15.238 | 3.195 | 21.398 |

Wall gồm khởi động, đọc bundle và lưu artifact của CLI; fit/eval lấy từ E01, eval gồm recommend. Dữ liệu thô từng trial (metrics đầy đủ K, diagnostics, config, manifest, timing, experiment hash và checkpoint) nằm tại `artifacts/ml1m/warm_topk_v1/<model>/<run_id>/`. Log orchestration, thời gian wall và số đo GPU theo trial nằm tại `artifacts/x01-b-tv23-20261223/trials.jsonl`.

## 3. Cấu hình chọn và ngân sách toàn nhóm

| Model | Params chọn | NDCG@10 | Run ID | Lượt tính / trần kế hoạch |
|---|---|---|---|---|
| POP | {} | 0.12612360857863567 | `20261223T085023Z-f9de5ce303e2` | 2/2 |
| ItemCF | neighborhood_size=100, shrinkage=0, block_size=256 | 0.1443862767331328 | `20261223T085058Z-bb19b00cd28a` | 9/9 |
| Content | features=["genres"] | 0.01274126706521404 | `20261221T165727Z-932d651ef61b` | 1/2 |
| UserCF | neighborhood_size=100, shrinkage=50, min_support=1, block_size=256 | 0.14377248622659972 | `20261223T085221Z-df730bd56809` | 9/9 |
| FP-Growth | min_support=0.05, min_confidence=0.3, max_len=3 | 0.13274078683204021 | `20261223T090030Z-0e66b6016ba3` | 7/10 |
| EASE | lambda=1000 | 0.14131499911413622 | `20261223T090045Z-7cb6966c29ab` | 3/4 |
| BPR-MF | embedding_dim=64, lr=0.001, reg=0.001, epochs=20, batch_size=2048, seed=42, device="cuda" | 0.14482344248747572 | `20261223T090157Z-a22845154fdb` | 10/12 |
| LightGCN | embedding_dim=64, layers=3, lr=0.005, reg=0.0001, epochs=15, batch_size=8192, seed=42, device="cuda" | 0.15150680824197565 | `20261223T090324Z-d4ecff16d4f2` | 10/12 |

TV1 đã dùng 21 lượt tính ngân sách (19 lượt mới). TV2/TV3 dùng 30 lượt tính ngân sách, trong đó 17 lượt mới, 4 pilot D03 và 9 pilot CPU khác fingerprint. Tổng toàn nhóm **51 lượt**, gồm 36/45 lượt validation mới X01-B theo trần nhóm. Thời gian wall cộng các lượt mới TV2/TV3 là 261.50 s (toàn phiên chạy 262.16 s); TV1 124,65 s như evidence trước. Không có lỗi trial. Lượt đầu kiểm tra bundle bị sandbox chặn đọc manifest trước khi fit; chạy lại với quyền đọc local thành công, không tính trial.

Bỏ các ô tùy chọn FP-Growth (.05,.50,3), (.02,.30,3), BPR dim=32 và LightGCN 20 epochs vì đã phủ lưới bắt buộc, có winner và đủ hai seed bổ sung. Giữ ngân sách replay còn lại cho X01-C nếu cần. Chín pilot CPU khác fingerprint không tham gia so sánh chọn cấu hình.

## 4. So sánh validation cả tám model

Tất cả metric dưới đây lấy từ các run đã chọn, neural dùng seed 42 để nhất quán với tiêu chí tuning. Coverage là tỷ lệ; Novelty tính bằng bit.

| Model | K | Precision | Recall | NDCG | Novelty | Coverage trước | Coverage sau | Score coverage | Unsupported | Fallback user/slot |
|---|---|---|---|---|---|---|---|---|---|---|
| POP | 5 | 0.122358 | 0.027832 | 0.130589 | 8.040860 | 0.022392 | 0.022392 | 1.000000 | 0 | 0 / 0 |
| POP | 10 | 0.113618 | 0.047749 | 0.126124 | 8.187647 | 0.033042 | 0.033042 | 1.000000 | 0 | 0 / 0 |
| POP | 20 | 0.097663 | 0.084029 | 0.123436 | 8.391963 | 0.050246 | 0.050246 | 1.000000 | 0 | 0 / 0 |
| ItemCF | 5 | 0.142276 | 0.032511 | 0.150041 | 8.365746 | 0.034681 | 0.034681 | 0.323339 | 1136946 | 0 / 0 |
| ItemCF | 10 | 0.128862 | 0.058328 | 0.144386 | 8.484167 | 0.052430 | 0.052430 | 0.323339 | 1136946 | 0 / 0 |
| ItemCF | 20 | 0.107215 | 0.089415 | 0.136698 | 8.645656 | 0.079192 | 0.079192 | 0.323339 | 1136946 | 0 / 0 |
| Content | 5 | 0.011789 | 0.002430 | 0.013075 | 13.377985 | 0.078646 | 0.078646 | 1.000000 | 0 | 0 / 0 |
| Content | 10 | 0.010772 | 0.006066 | 0.012741 | 13.600307 | 0.133534 | 0.133534 | 1.000000 | 0 | 0 / 0 |
| Content | 20 | 0.011687 | 0.010191 | 0.014284 | 13.458876 | 0.204806 | 0.204806 | 1.000000 | 0 | 0 / 0 |
| UserCF | 5 | 0.139024 | 0.032570 | 0.148931 | 8.435737 | 0.051611 | 0.051611 | 0.648484 | 590628 | 0 / 0 |
| UserCF | 10 | 0.125813 | 0.060217 | 0.143772 | 8.559474 | 0.077553 | 0.077553 | 0.648484 | 590628 | 0 / 0 |
| UserCF | 20 | 0.109350 | 0.100800 | 0.141615 | 8.744049 | 0.104588 | 0.104588 | 0.648484 | 590628 | 0 / 0 |
| FP-Growth | 5 | 0.129675 | 0.026627 | 0.135860 | 8.189978 | 0.025669 | 0.025669 | 0.026872 | 1635080 | 1 / 4 |
| FP-Growth | 10 | 0.120325 | 0.050367 | 0.132741 | 8.312586 | 0.038230 | 0.038230 | 0.026872 | 1635080 | 2 / 14 |
| FP-Growth | 20 | 0.104472 | 0.084711 | 0.129600 | 8.482538 | 0.051338 | 0.055434 | 0.026872 | 1635080 | 6 / 53 |
| EASE | 5 | 0.130894 | 0.041041 | 0.143414 | 8.760807 | 0.090388 | 0.090388 | 0.943560 | 94832 | 0 / 0 |
| EASE | 10 | 0.119106 | 0.074031 | 0.141315 | 8.927438 | 0.127526 | 0.127526 | 0.943560 | 94832 | 0 / 0 |
| EASE | 20 | 0.100711 | 0.119635 | 0.141345 | 9.131601 | 0.176679 | 0.176679 | 0.943560 | 94832 | 0 / 0 |
| BPR-MF | 5 | 0.134959 | 0.043262 | 0.148731 | 8.726491 | 0.096668 | 0.096668 | 0.943560 | 94832 | 0 / 0 |
| BPR-MF | 10 | 0.125000 | 0.064033 | 0.144823 | 8.880135 | 0.145003 | 0.145003 | 0.943560 | 94832 | 0 / 0 |
| BPR-MF | 20 | 0.105691 | 0.108741 | 0.143558 | 9.081547 | 0.202622 | 0.202622 | 0.943560 | 94832 | 0 / 0 |
| LightGCN | 5 | 0.148374 | 0.039225 | 0.159722 | 8.515822 | 0.069088 | 0.069088 | 0.943560 | 94832 | 0 / 0 |
| LightGCN | 10 | 0.128252 | 0.070794 | 0.151507 | 8.693523 | 0.105953 | 0.105953 | 0.943560 | 94832 | 0 / 0 |
| LightGCN | 20 | 0.106402 | 0.112789 | 0.147360 | 8.915650 | 0.161660 | 0.161660 | 0.943560 | 94832 | 0 / 0 |

FP-Growth NoRuleRate = 0/492 = 0.000000.

## 5. Hai neural model trên ba seed

| Model | Seed | Run ID | Precision@10 | Recall@10 | NDCG@10 | Novelty@10 |
|---|---|---|---|---|---|---|
| BPR-MF | 42 | `20261223T090157Z-a22845154fdb` | 0.125000 | 0.064033 | 0.144823 | 8.880135 |
| BPR-MF | 123 | `20261223T090220Z-5eaca86fa0b5` | 0.119512 | 0.063925 | 0.137066 | 8.871422 |
| BPR-MF | 2026 | `20261223T090245Z-4e141ed47b5a` | 0.123780 | 0.063102 | 0.143729 | 8.904339 |
| LightGCN | 42 | `20261223T090324Z-d4ecff16d4f2` | 0.128252 | 0.070794 | 0.151507 | 8.693523 |
| LightGCN | 123 | `20261223T090345Z-2f2e39cc3c19` | 0.125407 | 0.068853 | 0.148461 | 8.695437 |
| LightGCN | 2026 | `20261223T090406Z-6713ec27be07` | 0.125000 | 0.069530 | 0.148864 | 8.697986 |

- BPR-MF NDCG@10 trung bình 0.141872, sample SD 0.004199.
- LightGCN NDCG@10 trung bình 0.149611, sample SD 0.001654.

## 6. Tài nguyên và bàn giao evidence

| Model | Seed | Run ID | Fit (s) | Recommend (s) | Eval (s) | Peak RSS MiB | GPU memory MiB (sample) | Experiment hash |
|---|---|---|---|---|---|---|---|---|
| POP | null | `20261223T085023Z-f9de5ce303e2` | 0.000 | 2.992 | 3.221 | 159.410 | — | `5cf24a1f8a37eb030750f40ebc14b2768ed129e2b60eaae5137415665bf7ee92` |
| ItemCF | null | `20261223T085058Z-bb19b00cd28a` | 0.954 | 3.160 | 3.404 | 167.336 | — | `1965e667679cea85f0f714bde587cf99092eb0ff4ff29447a5c46a25f33225c1` |
| Content | null | `20261221T165727Z-932d651ef61b` | 0.004 | 10.087 | 11.208 | 157.191 | — | `38b3dd43cf5a34f1db764dfe7c91808c4a178090876c3c4697475e93163577e5` |
| UserCF | null | `20261223T085221Z-df730bd56809` | 3.086 | 4.432 | 4.661 | 168.609 | — | `ab89a7f08642b263eb552294bf1a9db956d02c50916c9c5a903239886a3a9713` |
| FP-Growth | null | `20261223T090030Z-0e66b6016ba3` | 8.081 | 2.363 | 2.664 | 207.648 | — | `1c72194b3197bd63b9804e788b090d9df20a517e1d951ac2896be90f045030e9` |
| EASE | null | `20261223T090045Z-7cb6966c29ab` | 2.684 | 3.628 | 3.849 | 372.219 | — | `d061ec0739d374590e8a29cea7996bc4a84830135bc60d3a0e72f77f27d6ea4a` |
| BPR-MF | 42 | `20261223T090157Z-a22845154fdb` | 18.276 | 2.665 | 2.890 | 1182.691 | 131 | `4864682744c906965ff2e239916d17e088a128f6dbabaf467fa49a8233e78d87` |
| BPR-MF | 123 | `20261223T090220Z-5eaca86fa0b5` | 17.872 | 2.699 | 2.924 | 1182.625 | 131 | `85d1c40d4f7df0cd5e587bf7be70ec4686e1ff3f24bd83dcfbb7c5a408cabcff` |
| BPR-MF | 2026 | `20261223T090245Z-4e141ed47b5a` | 19.246 | 2.653 | 2.882 | 1182.215 | 131 | `ba4fccfb51dd8706a5ddc479c52c651b4421a852f6a5ecdcac8b3f8134ebf4c4` |
| LightGCN | 42 | `20261223T090324Z-d4ecff16d4f2` | 15.423 | 2.901 | 3.145 | 1252.559 | 211 | `71e8c993232c5ec774ca96923e0905ecf8e319896bb15420f8f748a88ea00a7a` |
| LightGCN | 123 | `20261223T090345Z-2f2e39cc3c19` | 15.435 | 2.874 | 3.105 | 1252.941 | 211 | `5d476ed89064df9ab0b91c38fd27295572a80cc8165540f1adb34c508ea8e04c` |
| LightGCN | 2026 | `20261223T090406Z-6713ec27be07` | 15.238 | 2.954 | 3.195 | 1252.367 | 211 | `a95b0326908955d7cff156098304f0454645f89ef819e79743fcaa4ef2585317` |

GPU memory là đỉnh lấy mẫu toàn device qua nvidia-smi khoảng mỗi giây, có thể gồm CUDA context và tiến trình khác. E01 CLI nguyên bản ghi peak_vram_bytes=null; số đo này khác PyTorch max_memory_allocated trong pilot. Manifest cũ giữ nguyên. Các số đo pilot khác máy/revision chỉ dùng mô tả.

Từng lượt mới TV2/TV3 và hai GPU pilot đã đạt runner.verify_validation, đối chiếu fingerprint, config, protocol và chính xác 492 raw eligible user IDs tại mỗi K với D04. TV1 sử dụng evidence đã xác minh trước đó. Cấu hình JSON gốc được khôi phục sau trial. Content cần replay đúng cấu hình tại X01-C như TV1 đã ghi; các lựa chọn mới được bàn giao cho PM đối chiếu environment/source/lock và reviewer xác nhận. Chưa freeze hoặc mở test.

Tái lập dùng params hiệu lực trong config.json của run và CLI `.venv/Scripts/python.exe -m movie_rec.evaluation data/processed/ml1m/warm_topk_v1 --model <model>`, cùng các biến luồng CPU và môi trường CUDA đã ghi. Giữ artifacts local. AI thực thi lưới, kiểm tra evidence và tổng hợp; reviewer TV1/TV2/TV3 kiểm tra độc lập công thức, số liệu, quyết định và PM duyệt giai đoạn X01-C.

**X01-B COMPLETED**
