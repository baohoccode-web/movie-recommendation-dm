# X01 · Final test benchmark MovieLens 1M

23/12/2026 · PM APPROVED X01-D · [Kế hoạch](x01_benchmark_plan.md) · [Validation](x01_b_validation.md) · [Danh sách cấu hình đã duyệt](x01_c_final_config.md)

## 1. Protocol, environment và provenance

- Dùng bundle `data/processed/ml1m/warm_topk_v1`, processed fingerprint `515f4540dd4f562784b410c8423befa2b8d0a2565d3a4790b35db1795a30cf9c`, train split fingerprint `9c660c3df74e284309999cbcfe3627bf32d7b472a9b612f28bd433a4cc190c3f`. Global temporal 80/10/10; positive ≥4; train-only; full ranking, loại toàn bộ prior rating; K=5/10/20, novelty alpha=1.
- Preflight E01 12/12, freeze đủ 12 run được PM duyệt và verify_frozen tất cả trước khi chạy test. Cấu hình chính xác theo config.json từng run, giữ status/params/seed/device. CLI tuần tự `python -m movie_rec.evaluation <bundle> --model <id> --test-from <validation-run>`. Mỗi experiment hash chỉ một lần gọi test, không retry và không refit. E01 POP loader tái tính popularity trên train theo contract để xác minh checkpoint (fit_seconds của runner vẫn null).
- Git `923bb75e9da523691de029721ff32fa10bb83709`, source hash `9124e47639f8badd10bbc9fd7f554f78b0bcba2713927ec09b0e02f68ce59205`, lock SHA-256 `f99697ab29825ef7af1373501e032423fc2aba800b061a8842ab223a44017447`. Python 3.12.16; numpy 2.5.5, scipy 1.18.1, pandas 3.1.2, pyarrow 26.0.1. CPU/core như X01-B, Windows 11; OMP/OpenBLAS/MKL một luồng.
- Neural dùng lại môi trường NVIDIA GeForce RTX 4050 Laptop GPU, Torch 2.16.0+cu132, CUDA 13.2, driver 621.47 từ X01-B. E01 đánh giá checkpoint, các latent adapter chấm điểm NumPy. GPU peak từ E01 là null; peak RSS thực đo trong manifest.
- 12/12 test run hoàn thành và đạt đối chiếu config/manifest/checkpoint inventory, liên kết SHA-256 validation manifest và fit_seconds=null. Từng K có đúng 990 raw eligible user IDs giống hệt nhau giữa các test run, 3.388.756 candidate scores, 43.482 relevant pairs khớp D03. Đối chiếu cohort lấy từ Parquet test đã sinh, không mở lại nhãn test.

## 2. So sánh tám model trên test

Deterministic dùng một run, neural dùng mean ± sample SD trên cả ba seed. Precision/Recall/NDCG macro, novelty bit, coverage tỷ lệ (0–1).

| Model | K | Precision | Recall | NDCG | Novelty | Coverage trước | Coverage sau |
|---|---|---|---|---|---|---|---|
| POP | 5 | 0.215152 | 0.031894 | 0.223696 | 8.038153 | 0.025669 | 0.025669 |
| POP | 10 | 0.191111 | 0.055395 | 0.208176 | 8.181648 | 0.039596 | 0.039596 |
| POP | 20 | 0.166212 | 0.089946 | 0.195125 | 8.383805 | 0.061715 | 0.061715 |
| ItemCF | 5 | 0.238990 | 0.037451 | 0.251477 | 8.371814 | 0.045877 | 0.045877 |
| ItemCF | 10 | 0.208990 | 0.058589 | 0.230327 | 8.483117 | 0.067176 | 0.067176 |
| ItemCF | 20 | 0.182525 | 0.096713 | 0.215986 | 8.651075 | 0.100492 | 0.100492 |
| Content | 5 | 0.025051 | 0.002442 | 0.026610 | 13.280419 | 0.114691 | 0.114691 |
| Content | 10 | 0.024646 | 0.004508 | 0.025734 | 13.475887 | 0.179956 | 0.179956 |
| Content | 20 | 0.023030 | 0.009818 | 0.025187 | 13.397334 | 0.265429 | 0.265429 |
| UserCF | 5 | 0.238384 | 0.038750 | 0.252102 | 8.442083 | 0.069088 | 0.069088 |
| UserCF | 10 | 0.214848 | 0.065668 | 0.236302 | 8.565079 | 0.094757 | 0.094757 |
| UserCF | 20 | 0.188232 | 0.107696 | 0.223417 | 8.743754 | 0.126707 | 0.126707 |
| FP-Growth | 5 | 0.222828 | 0.032481 | 0.236467 | 8.188929 | 0.031404 | 0.031404 |
| FP-Growth | 10 | 0.199394 | 0.054202 | 0.219152 | 8.304460 | 0.043965 | 0.045603 |
| FP-Growth | 20 | 0.172929 | 0.095347 | 0.205044 | 8.477547 | 0.055161 | 0.066357 |
| EASE | 5 | 0.245859 | 0.043038 | 0.260424 | 8.770554 | 0.112780 | 0.112780 |
| EASE | 10 | 0.215960 | 0.073290 | 0.241255 | 8.934169 | 0.151283 | 0.151283 |
| EASE | 20 | 0.187980 | 0.124200 | 0.229676 | 9.140462 | 0.199072 | 0.199072 |
| BPR-MF | 5 | 0.242155 ± 0.001822 | 0.040518 ± 0.002441 | 0.257310 ± 0.002636 | 8.722700 ± 0.009293 | 0.127890 ± 0.002050 | 0.127890 ± 0.002050 |
| BPR-MF | 10 | 0.214444 ± 0.000728 | 0.067861 ± 0.001324 | 0.238540 ± 0.002035 | 8.870161 ± 0.009136 | 0.177863 ± 0.002749 | 0.177863 ± 0.002749 |
| BPR-MF | 20 | 0.186094 ± 0.000855 | 0.112357 ± 0.001705 | 0.224967 ± 0.001838 | 9.055928 ± 0.007656 | 0.243492 ± 0.000417 | 0.243492 ± 0.000417 |
| LightGCN | 5 | 0.245387 ± 0.001516 | 0.043642 ± 0.000739 | 0.258530 ± 0.001567 | 8.517956 ± 0.000161 | 0.086383 ± 0.003414 | 0.086383 ± 0.003414 |
| LightGCN | 10 | 0.221953 ± 0.001779 | 0.070860 ± 0.000336 | 0.243641 ± 0.000610 | 8.686894 ± 0.004911 | 0.126161 ± 0.000985 | 0.126161 ± 0.000985 |
| LightGCN | 20 | 0.189074 ± 0.001369 | 0.113055 ± 0.000360 | 0.227859 ± 0.000710 | 8.906582 ± 0.006714 | 0.184690 ± 0.003141 | 0.184690 ± 0.003141 |

## 3. Chi tiết từng run và seed

| Model | Seed | K | Precision | Recall | NDCG | Novelty | Cov. trước | Cov. sau | Score coverage | Unsupported | Fallback user/slot | User fallback rate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| POP | null | 5 | 0.215152 | 0.031894 | 0.223696 | 8.038153 | 0.025669 | 0.025669 | 1.000000 | 0 | 0 / 0 | 0.000000 |
| POP | null | 10 | 0.191111 | 0.055395 | 0.208176 | 8.181648 | 0.039596 | 0.039596 | 1.000000 | 0 | 0 / 0 | 0.000000 |
| POP | null | 20 | 0.166212 | 0.089946 | 0.195125 | 8.383805 | 0.061715 | 0.061715 | 1.000000 | 0 | 0 / 0 | 0.000000 |
| ItemCF | null | 5 | 0.238990 | 0.037451 | 0.251477 | 8.371814 | 0.045877 | 0.045877 | 0.303813 | 2359207 | 0 / 0 | 0.000000 |
| ItemCF | null | 10 | 0.208990 | 0.058589 | 0.230327 | 8.483117 | 0.067176 | 0.067176 | 0.303813 | 2359207 | 0 / 0 | 0.000000 |
| ItemCF | null | 20 | 0.182525 | 0.096713 | 0.215986 | 8.651075 | 0.100492 | 0.100492 | 0.303813 | 2359207 | 0 / 0 | 0.000000 |
| Content | null | 5 | 0.025051 | 0.002442 | 0.026610 | 13.280419 | 0.114691 | 0.114691 | 1.000000 | 0 | 0 / 0 | 0.000000 |
| Content | null | 10 | 0.024646 | 0.004508 | 0.025734 | 13.475887 | 0.179956 | 0.179956 | 1.000000 | 0 | 0 / 0 | 0.000000 |
| Content | null | 20 | 0.023030 | 0.009818 | 0.025187 | 13.397334 | 0.265429 | 0.265429 | 1.000000 | 0 | 0 / 0 | 0.000000 |
| UserCF | null | 5 | 0.238384 | 0.038750 | 0.252102 | 8.442083 | 0.069088 | 0.069088 | 0.638209 | 1226022 | 0 / 0 | 0.000000 |
| UserCF | null | 10 | 0.214848 | 0.065668 | 0.236302 | 8.565079 | 0.094757 | 0.094757 | 0.638209 | 1226022 | 0 / 0 | 0.000000 |
| UserCF | null | 20 | 0.188232 | 0.107696 | 0.223417 | 8.743754 | 0.126707 | 0.126707 | 0.638209 | 1226022 | 0 / 0 | 0.000000 |
| FP-Growth | null | 5 | 0.222828 | 0.032481 | 0.236467 | 8.188929 | 0.031404 | 0.031404 | 0.026271 | 3299731 | 1 / 5 | 0.001010 |
| FP-Growth | null | 10 | 0.199394 | 0.054202 | 0.219152 | 8.304460 | 0.043965 | 0.045603 | 0.026271 | 3299731 | 6 / 26 | 0.006061 |
| FP-Growth | null | 20 | 0.172929 | 0.095347 | 0.205044 | 8.477547 | 0.055161 | 0.066357 | 0.026271 | 3299731 | 14 / 137 | 0.014141 |
| EASE | null | 5 | 0.245859 | 0.043038 | 0.260424 | 8.770554 | 0.112780 | 0.112780 | 0.943658 | 190930 | 0 / 0 | 0.000000 |
| EASE | null | 10 | 0.215960 | 0.073290 | 0.241255 | 8.934169 | 0.151283 | 0.151283 | 0.943658 | 190930 | 0 / 0 | 0.000000 |
| EASE | null | 20 | 0.187980 | 0.124200 | 0.229676 | 9.140462 | 0.199072 | 0.199072 | 0.943658 | 190930 | 0 / 0 | 0.000000 |
| BPR-MF | 42 | 5 | 0.244040 | 0.043320 | 0.260351 | 8.723081 | 0.130257 | 0.130257 | 0.943658 | 190930 | 0 / 0 | 0.000000 |
| BPR-MF | 42 | 10 | 0.215051 | 0.069354 | 0.240885 | 8.871959 | 0.175314 | 0.175314 | 0.943658 | 190930 | 0 / 0 | 0.000000 |
| BPR-MF | 42 | 20 | 0.186313 | 0.112251 | 0.226675 | 9.060795 | 0.243856 | 0.243856 | 0.943658 | 190930 | 0 / 0 | 0.000000 |
| BPR-MF | 123 | 5 | 0.242020 | 0.038845 | 0.255915 | 8.713222 | 0.126707 | 0.126707 | 0.943658 | 190930 | 0 / 0 | 0.000000 |
| BPR-MF | 123 | 10 | 0.214646 | 0.066833 | 0.237498 | 8.860259 | 0.177499 | 0.177499 | 0.943658 | 190930 | 0 / 0 | 0.000000 |
| BPR-MF | 123 | 20 | 0.185152 | 0.110707 | 0.223022 | 9.047103 | 0.243583 | 0.243583 | 0.943658 | 190930 | 0 / 0 | 0.000000 |
| BPR-MF | 2026 | 5 | 0.240404 | 0.039390 | 0.255665 | 8.731796 | 0.126707 | 0.126707 | 0.943658 | 190930 | 0 / 0 | 0.000000 |
| BPR-MF | 2026 | 10 | 0.213636 | 0.067395 | 0.237236 | 8.878265 | 0.180776 | 0.180776 | 0.943658 | 190930 | 0 / 0 | 0.000000 |
| BPR-MF | 2026 | 20 | 0.186818 | 0.114112 | 0.225202 | 9.059885 | 0.243037 | 0.243037 | 0.943658 | 190930 | 0 / 0 | 0.000000 |
| LightGCN | 42 | 5 | 0.243838 | 0.043219 | 0.257510 | 8.517915 | 0.082469 | 0.082469 | 0.943658 | 190930 | 0 / 0 | 0.000000 |
| LightGCN | 42 | 10 | 0.223030 | 0.070852 | 0.244109 | 8.685843 | 0.125068 | 0.125068 | 0.943658 | 190930 | 0 / 0 | 0.000000 |
| LightGCN | 42 | 20 | 0.190505 | 0.112943 | 0.228651 | 8.903098 | 0.184599 | 0.184599 | 0.943658 | 190930 | 0 / 0 | 0.000000 |
| LightGCN | 123 | 5 | 0.246869 | 0.044496 | 0.260333 | 8.517821 | 0.088749 | 0.088749 | 0.943658 | 190930 | 0 / 0 | 0.000000 |
| LightGCN | 123 | 10 | 0.219899 | 0.070528 | 0.242951 | 8.682594 | 0.126980 | 0.126980 | 0.943658 | 190930 | 0 / 0 | 0.000000 |
| LightGCN | 123 | 20 | 0.187778 | 0.112764 | 0.227278 | 8.902327 | 0.181595 | 0.181595 | 0.943658 | 190930 | 0 / 0 | 0.000000 |
| LightGCN | 2026 | 5 | 0.245455 | 0.043213 | 0.257746 | 8.518134 | 0.087930 | 0.087930 | 0.943658 | 190930 | 0 / 0 | 0.000000 |
| LightGCN | 2026 | 10 | 0.222929 | 0.071200 | 0.243862 | 8.692245 | 0.126434 | 0.126434 | 0.943658 | 190930 | 0 / 0 | 0.000000 |
| LightGCN | 2026 | 20 | 0.188939 | 0.113459 | 0.227649 | 8.914322 | 0.187875 | 0.187875 | 0.943658 | 190930 | 0 / 0 | 0.000000 |

FP-Growth NoRuleRate:

- 1/990 = 0.001010.

## 4. Neural diagnostics và thời gian trung bình

Mean ± sample SD (n−1) từ các run riêng, giữ đủ ba seed.

| Model | K | Score coverage | Unsupported | Fallback users | Fallback slots | User fallback rate |
|---|---|---|---|---|---|---|
| BPR-MF | 5 | 0.943658 ± 0.000000 | 190930.000000 ± 0.000000 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 |
| BPR-MF | 10 | 0.943658 ± 0.000000 | 190930.000000 ± 0.000000 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 |
| BPR-MF | 20 | 0.943658 ± 0.000000 | 190930.000000 ± 0.000000 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 |
| LightGCN | 5 | 0.943658 ± 0.000000 | 190930.000000 ± 0.000000 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 |
| LightGCN | 10 | 0.943658 ± 0.000000 | 190930.000000 ± 0.000000 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 |
| LightGCN | 20 | 0.943658 ± 0.000000 | 190930.000000 ± 0.000000 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 |

| Model | Load (s) | Recommend (s) | Eval (s) | Wall (s) |
|---|---|---|---|---|
| BPR-MF | 0.012642 ± 0.001187 | 6.356810 ± 0.579908 | 6.892805 ± 0.577762 | 8.609469 ± 0.640287 |
| LightGCN | 0.016231 ± 0.001085 | 7.179338 ± 0.518181 | 7.857886 ± 0.390467 | 9.975899 ± 0.322867 |

## 5. Run ID, cấu hình và thời gian thực tế

Mỗi test directory tại `artifacts/ml1m/warm_topk_v1/<model>/test-<experiment_hash>/`. Manifest, config, metrics, checkpoint, per_user.parquet, logs/timing.json lưu nguyên tại local.

| Model | Seed | Device | Validation run ID | Test run ID | Params | Config hash | Validation manifest SHA-256 |
|---|---|---|---|---|---|---|---|
| POP | null | cpu | `20261223T085023Z-f9de5ce303e2` | `test-5cf24a1f8a37eb030750f40ebc14b2768ed129e2b60eaae5137415665bf7ee92` | `{}` | `cb4cb7b779890aa087a636f2af49b9ea03cf79a2550898f14773c2a4717439a1` | `93681006ee4d500c02f69a4fb936e9595636a0d89fde7367cb9dc8128e9771be` |
| ItemCF | null | cpu | `20261223T085058Z-bb19b00cd28a` | `test-1965e667679cea85f0f714bde587cf99092eb0ff4ff29447a5c46a25f33225c1` | `{"neighborhood_size":100,"shrinkage":0,"block_size":256}` | `875d93583eae7c886fcec3fb2eb2be6b57a32dd4d2a1e61cf9f41bb2ac55f96f` | `bff0ece630f42d66d44333d2275d39378cc75ff1e1cbde0e04a03201ef518042` |
| Content | null | cpu | `20261223T090833Z-791a1e0fd728` | `test-38b3dd43cf5a34f1db764dfe7c91808c4a178090876c3c4697475e93163577e5` | `{"features":["genres"]}` | `b26b84841ea9a75af1c630428224a9bb8301c992e2f8b78f73de334ef9f0b092` | `24db713bab42d41021b59c301f9743dbefe3e96c4cfe372009bc51fd116f9e52` |
| UserCF | null | cpu | `20261223T085221Z-df730bd56809` | `test-ab89a7f08642b263eb552294bf1a9db956d02c50916c9c5a903239886a3a9713` | `{"neighborhood_size":100,"shrinkage":50,"min_support":1,"block_size":256}` | `fdf66925c3e1f808a996503baa850cf6f63f762d09322eb2f377923b4ccf8d2b` | `1472335543a23155733f705922176880377cee5cc9535c477c5b6ee5d331bebe` |
| FP-Growth | null | cpu | `20261223T090030Z-0e66b6016ba3` | `test-1c72194b3197bd63b9804e788b090d9df20a517e1d951ac2896be90f045030e9` | `{"min_support":0.05,"min_confidence":0.3,"max_len":3}` | `a01b3fd85b22c3cba5e6512dc175190aed4b840607499726a036e132ccc4e3d0` | `8fe305b5501b4b43d7be1108bcc1b2bca5f35db18309e01f77463999f71e4aaa` |
| EASE | null | cpu | `20261223T090045Z-7cb6966c29ab` | `test-d061ec0739d374590e8a29cea7996bc4a84830135bc60d3a0e72f77f27d6ea4a` | `{"lambda":1000}` | `d83a3baabe7e1b727780fde9211ae1eb549adc9a1b6448e52541a1d361b35187` | `a8f9f12eaeed38dff8dc3cc453b8df5ff0b0b9ed7ad78ef1367cafc95a8bf419` |
| BPR-MF | 42 | cuda | `20261223T090157Z-a22845154fdb` | `test-4864682744c906965ff2e239916d17e088a128f6dbabaf467fa49a8233e78d87` | `{"embedding_dim":64,"lr":0.001,"reg":0.001,"epochs":20,"batch_size":2048,"seed":42,"device":"cuda"}` | `c6002bc586f72f6da2e0c530a3e83409c3ae5f3c669d970eeadd92537f9ce669` | `cba1adced435f7aff2990d07e3ff25495138e85a91a58bef207c47d3c4840052` |
| BPR-MF | 123 | cuda | `20261223T090220Z-5eaca86fa0b5` | `test-85d1c40d4f7df0cd5e587bf7be70ec4686e1ff3f24bd83dcfbb7c5a408cabcff` | `{"embedding_dim":64,"lr":0.001,"reg":0.001,"epochs":20,"batch_size":2048,"seed":123,"device":"cuda"}` | `53920a3f022d48e1456e12f76d120f203bf6de2a8a2db4ded184409d0426dd30` | `e7ee9a521eda8a7026bf69518adf1497edd9332f3213f8fe31c099b778f708d2` |
| BPR-MF | 2026 | cuda | `20261223T090245Z-4e141ed47b5a` | `test-ba4fccfb51dd8706a5ddc479c52c651b4421a852f6a5ecdcac8b3f8134ebf4c4` | `{"embedding_dim":64,"lr":0.001,"reg":0.001,"epochs":20,"batch_size":2048,"seed":2026,"device":"cuda"}` | `6bf15dac008df8804c3032001d23c9b16c5eb18c80aa1d90b13292daead81b92` | `c6723c36f4aa16938a8d3bff8cf1ea42e7ee423f50fb4c4c2e2f4dd71c2cf945` |
| LightGCN | 42 | cuda | `20261223T090324Z-d4ecff16d4f2` | `test-71e8c993232c5ec774ca96923e0905ecf8e319896bb15420f8f748a88ea00a7a` | `{"embedding_dim":64,"layers":3,"lr":0.005,"reg":0.0001,"epochs":15,"batch_size":8192,"seed":42,"device":"cuda"}` | `43ae55dbca1ef691496973628a60aa8991f28530027eda73e7fca0c91a82d87d` | `7834e50ba9b2be1b06cde553f1cf632f4babb5bde6545f7591a532bd9e81f4ac` |
| LightGCN | 123 | cuda | `20261223T090345Z-2f2e39cc3c19` | `test-5d476ed89064df9ab0b91c38fd27295572a80cc8165540f1adb34c508ea8e04c` | `{"embedding_dim":64,"layers":3,"lr":0.005,"reg":0.0001,"epochs":15,"batch_size":8192,"seed":123,"device":"cuda"}` | `2e4570433ab53755a72e8ba8f7da71e803b7bf4df83477c794e3a3944f62f859` | `7c43bfc452b7b471f4470427c10f356fdde43b7136f66e80cccb274cf745e4c2` |
| LightGCN | 2026 | cuda | `20261223T090406Z-6713ec27be07` | `test-a95b0326908955d7cff156098304f0454645f89ef819e79743fcaa4ef2585317` | `{"embedding_dim":64,"layers":3,"lr":0.005,"reg":0.0001,"epochs":15,"batch_size":8192,"seed":2026,"device":"cuda"}` | `41f557dd74c02f19bbd5a7a3466e0b6733f7e052e74d80ae3cbca80bd7b5fff4` | `ac1bde5dc26d627961e65e9b1f832a960d8ef70680389399e0dc0be8600b1b87` |

Model status = `proposed_pilot_defaults` theo artifact. Test run ID chứa nguyên experiment hash; manifest có version/config/data/source/lock và hash tất cả file evidence. Model config gốc được phục hồi sau mỗi lượt.

| Model | Seed | Load (s) | Recommend (s) | Eval (s) | Wall (s) | Peak RSS MiB |
|---|---|---|---|---|---|---|
| POP | null | 0.003045 | 6.773955 | 7.236137 | 8.845360 | 167.675781 |
| ItemCF | null | 0.022531 | 6.303265 | 6.775439 | 8.514478 | 172.394531 |
| Content | null | 0.005318 | 7.066604 | 7.525279 | 9.114592 | 168.695312 |
| UserCF | null | 0.032317 | 9.303855 | 9.768421 | 11.556649 | 174.132812 |
| FP-Growth | null | 0.497156 | 3.789399 | 4.247361 | 6.427337 | 185.671875 |
| EASE | null | 0.141826 | 7.560410 | 8.082575 | 10.063867 | 363.421875 |
| BPR-MF | 42 | 0.014008 | 6.611374 | 7.084360 | 8.734105 | 169.968750 |
| BPR-MF | 123 | 0.011864 | 5.693159 | 6.243594 | 7.916027 | 169.640625 |
| BPR-MF | 2026 | 0.012054 | 6.765896 | 7.350461 | 9.178274 | 170.738281 |
| LightGCN | 42 | 0.016843 | 6.591936 | 7.421848 | 9.636725 | 170.320312 |
| LightGCN | 123 | 0.014978 | 7.374391 | 7.976572 | 10.011457 | 170.710938 |
| LightGCN | 2026 | 0.016873 | 7.571686 | 8.175239 | 10.279515 | 171.792969 |

Tổng thời gian wall của các test thành công: 110.278 s. Eval gồm recommend; wall gồm startup, load/verify, save và evaluation.

## 6. Ngân sách và kết luận

52 lượt tính ngân sách validation (37 lượt mới, 15 pilot đã tính). Final test 12/12 lượt hoàn thành, 0 lỗi. Giữ tất cả seed như PM duyệt. Log CLI và journal chạy tại `artifacts/x01-d-20261223/`.
LightGCN có NDCG@10 cao nhất trên test theo cách tổng hợp đã duyệt (0.243641).
Thứ tự NDCG@10: LightGCN 0.243641, EASE 0.241255, BPR-MF 0.238540, UserCF 0.236302, ItemCF 0.230327, FP-Growth 0.219152, POP 0.208176, Content 0.025734. Các kết quả mô tả warm test cohort, việc phân tích chi tiết theo cohort thuộc X02.

AI thực thi đúng danh sách PM phê duyệt, kiểm tra provenance R03/R04 và tổng hợp từ artifact thực. Reviewer TV1/TV2/TV3 xác nhận độc lập evidence và diễn giải; không thay đổi thuật toán, dependency, protocol hoặc cấu hình đã chọn trước test.

**X01 COMPLETED**
