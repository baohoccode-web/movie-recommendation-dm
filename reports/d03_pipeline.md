# D03 — Data Preparation & Unified Preprocessing Pipeline

**TV1 · MovieLens 1M · 19/12/2026 · Ready for D03 acceptance**

## 1. Pre-flight và Git traceability

TV1 đã phê duyệt D02 Final Review, commit local và push D01/D02. Xác minh remote bằng `git ls-remote` sau push:

| Branch | Commit SHA đã xác minh |
|---|---|
| `feat/d01-data-acquisition` | `a24f0b20b0ad3ce676c40457c3c24a878820287a` |
| `feat/d02-exploratory-data-analysis` | `9fa148eafc82d9a55e4d2e54d8ed719888c4e433` |
| `main` | `6dd28b11a287fe65ef5c3949c58dcb047371503d` |

Branch D03 `feat/d03-data-preparation` được tạo từ D02 SHA trên. D03 còn working tree chờ nghiệm thu. Pre-flight D01 revalidation đạt, 58/58 tests hiện có và Ruff đạt, source/lock/report fingerprints D02 khớp. Archive SHA-256 `a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20` được kiểm chứng D01, gồm official MD5 và SHA-256 của raw files đối chiếu từng archive member. D03 phát hiện được nếu source fingerprints hoặc protocol/cutoff lệch [D02 evidence](d02_protocol_readiness.json), dừng trước publication.

Các đề xuất D004, D005 được TV1 xác nhận trong đặc tả D03, sensitivity ID riêng được thêm; [decision log](../docs/12_decisions.md) ghi rõ approval và các interface/scoring decisions cần D04 review. D02 report/JSON đã review được giữ nguyên làm pinned evidence. D03 config thêm trạng thái approved và exact cutoff từ D02; D02 historical provenance nằm trong commit D02.

## 2. Deliverables và architecture

- [preparation.py](../src/movie_rec/data/preparation.py): `IndexMapping`, `IndexMappings`, `Interactions`, `TrainBundle`, `EvaluationPartition`, deterministic split, CSR, activity, feature và cohort preparation.
- [prepared_io.py](../src/movie_rec/data/prepared_io.py): schema/version, typed artifact storage, fingerprint, checksum, staging/reuse, `load_train_bundle` và `load_evaluation_partition` riêng.
- [prepare.py](../src/movie_rec/data/prepare.py): CLI, resolved config, D01 verification, đối chiếu D02 counts/cutoff và roundtrip.
- [Primary config](../configs/protocols/warm_topk_v1.json), [sensitivity config](../configs/protocols/warm_topk_dev70_v1.json), optional extra `pipeline` với SciPy, updated `uv.lock` và locked CI.
- [Synthetic unit](../tests/unit/test_preparation.py), [synthetic integration](../tests/integration/test_prepare_pipeline.py), [data schema](../docs/03_datasets.md), [pipeline/loader/layout](../docs/05_data_pipeline.md), [protocol](../docs/06_evaluation.md), [setup](../docs/09_setup.md), roadmap/decision log/README.
- [Primary aggregate JSON](d03_ml1m_primary.json), [sensitivity aggregate JSON](d03_ml1m_sensitivity.json), processed bundles ở `data/processed/ml1m/<protocol_id>/` (Git-ignored).

```mermaid
flowchart TD
    raw[MovieLens 1M raw D01 verified] --> loader[Normalized ratings and movie metadata]
    loader --> split[Exact temporal event ranks and ties]
    split --> train[Train only]
    split --> val[Validation labels]
    split --> test[Fixed primary test labels]
    train --> mapping[Sorted train ID maps]
    mapping --> model[TrainBundle: explicit, observed, positive CSR + train features]
    mapping --> eval[EvaluationPartition: mapped held-out events + unknown flags]
    val --> eval
    test --> eval
    train --> eval
    eval --> prior[Prior observed + relevant + eligible users]
    model --> store[Local staged NPZ/JSON + checksums]
    prior --> store
    store --> trainer[load_train_bundle]
    store --> evaluator[load_evaluation_partition]
```

Sensitivity lấy development horizon từ global split, tính train cutoff riêng và chỉ publish train/validation. Model reader chỉ mở `train/`; evaluator reader mở mapping và partition cần đánh giá. Directory structure và versioned interface ở docs/05. Scorer raw-ID API hiện có giữ nguyên như D04 pending contract. File policy là software boundary: model implementer vẫn có trách nhiệm chỉ sử dụng TrainBundle trong `fit`, không đọc trực tiếp evaluation file.

## 3. Schema chuẩn hóa và storage

| Artifact/group | Kiểu và semantics |
|---|---|
| `catalog/users.npz` | `user_ids:int64`, raw IDs; demographics/zip-code không đưa vào features |
| `catalog/movies.json`, `train/movies.json` | UTF-8 `item_id:int, title:str, genres:list[str]`; train metadata theo sorted mapping, full catalog lưu riêng |
| `train/mapping.npz` | Ascending unique `user_ids`, `item_ids` int64. `encode(raw)` trả index hoặc -1; `decode(index)` trả raw ID, reject unknown/invalid index |
| `*/ratings.npz` | user_id/item_id/timestamp int64 (Unix UTC), rating float32 giữ chính xác giá trị 1–5 gốc; user_index/item_index int64; unknown_user/unknown_item bool |
| `train/explicit.npz` | float32 sparse CSR rating value, một entry trên mỗi observed pair |
| `train/observed.npz`, `train/positive.npz` | uint8 binary CSR, all train observations và threshold ≥4 |
| `train/features.npz` | 18 genre labels; item multi-hot uint8 (I×18), mean positive-history profile float32 (U×18) |
| `train/activity.npz` | int64 vectors `user_observed_count`, `user_positive_count`, `item_observed_count`, `item_positive_count` |
| `evaluation/{validation,test}/` | Ratings, binary `prior_observed.npz`, binary `relevant.npz`, `eligible_users.npz` int64 (train user indices) |
| `manifest.json` | `ml1m-prepared-v1`, `sorted-raw-id-v1`, `d03-v1`, source fingerprint, protocol/config/lock/source checksums, base revision, actual counts/ratios/cutoffs, split and mapping fingerprints, artifact SHA-256/bytes, validation, cohorts and prepared identity |

NPZ lưu mảng numerical typed, CSR lưu data/index arrays/row pointers trực tiếp, có thể load với SciPy và NumPy mà không thêm Parquet engine. JSON phù hợp metadata nhỏ và manifest dễ kiểm tra. Sparse binary feedback dùng giá trị 1 cho observed/positive; explicit rating vắng mặt là missing, `observed` là mask xác định rating đã quan sát. Không tạo dense user-item arrays, không impute missing thành rating 0. Phần dense duy nhất là feature metadata U×18 và I×18. Sorted mapping từ train phù hợp sparse indexing, graph nodes và matrix factorization, không phụ thuộc khoảng trống raw IDs.

## 4. Primary split — `warm_topk_v1`

Timestamp rank dùng exact `ceil(N×f)` và gán toàn bộ nhóm cùng timestamp vào phía trước cutoff; row order timestamp/raw IDs deterministic. Full dataset 1.000.209 events, 1.000.209 unique pairs. Không drop, normalize value hoặc shuffle trước split.

| Partition | Records | Actual % full | Unique users | Unique items | Rating ≥4 |
|---|---:|---:|---:|---:|---:|
| Train | 800.168 | 80,00008% | 5.400 | 3.662 | 463.021 |
| Validation | 100.021 | 10,00001% | 1.134 | 3.305 | 57.809 |
| Test (fixed audit) | 100.020 | 9,99991% | 1.209 | 3.407 | 54.451 |

- Train cutoff 02/12/2000 14:52:18 UTC = `975768738`, 4 tied rows; actual cumulative 800.168.
- Development end 29/12/2000 23:43:34 UTC = `978133414`, 1 tied row; cumulative 900.189.
- Both cutoffs match D02 exactly. Chronological pairwise disjointness, complete row coverage, original explicit values and no held-out edges in train matrices verified.
- User mapping fingerprint `77b6ec0a59b319b0097fade0a2f557a3f67b294db0e90c7a6b9c99811bec009d`; item mapping `37e20be082031af57d1a83cf13dad9ad858c6a6c2ee89a52fd9e5d5407fa99cf`.
- Processed fingerprint `515f4540dd4f562784b410c8423befa2b8d0a2565d3a4790b35db1795a30cf9c`.

### Primary warm/cohort preparation

Candidate catalog includes every item with any train rating. Validation prior observation is train; test prior is train plus all validation observed pairs on mapped train axes. Unknown raw events remain in respective NPZ files with flags/sentinel -1. Warm eligibility uses train-positive history and at least one distinct rating≥4 item inside train catalog unseen at cutoff. `relevant` CSR has entries only for eligible users. Candidate sets are generated lazily from CSR history to avoid storing dense user × item candidates.

| Statistic | Validation | Test feasibility |
|---|---:|---:|
| Cold users vs train | 611 | 200 |
| Cold items vs train | 16 | 33 |
| New users/items vs prior history | 611 / 16 | 29 / 28 |
| Events with unknown user ID | 76.177 | 19.325 |
| Events with unknown item ID | 17 | 98 |
| Events with any unknown ID | 76.181 | 19.412 |
| Warm eligible users | **492** | **990** |
| Relevant pairs / distinct relevant items | 12.648 / 2.272 | 43.482 / 2.904 |
| Candidate count median (min–max) | 3.489,5 (2.222–3.658) | 3.501 (1.634–3.660) |
| Total candidate score entries | 1.680.231 | 3.388.756 |
| Eligible users with ≥20 candidates | 492 | 990 |

| Exclusive active-user reason (D02 order) | Validation | Test |
|---|---:|---:|
| Cold (no train rating) | 611 | 200 |
| Observed with no train positive | 0 | 2 |
| No partition positive | 31 | 16 |
| Positive items all cold | 0 | 1 |
| In-catalog positives all previously seen | 0 | 0 |
| Eligible | 492 | 990 |

Train users with no validation/test event are 4.877/4.391 respectively, excluded from active cohort denominator. Primary 492/990 and all pair/candidate counts match D02 audit. Test labels only loaded for fixed feasibility/evaluation preparation. Validation cohort is selective (D02 readiness: 492/5.396 train-positive users); preserve warm returning interpretation, no generalization to all users. No test metrics or hyperparameter tuning.

## 5. Development sensitivity — `warm_topk_dev70_v1`

Separate protocol and mapping. Original fixed development horizon has 900.189 events; use exact 7/9 of development (`ceil` target 700.147), cutoff `974862386` = 22/11/2000 03:06:26 UTC, 4 tied rows, actual 700.148 (overshoot 1). Same fixed dev end, no test artifact; 100.020 outside-horizon events are excluded by time only, not based on labels or IDs. Primary artifacts unchanged.

| Partition | Records | % development | % full | Users/items | Positive pairs |
|---|---:|---:|---:|---:|---:|
| Train | 700.148 | 77,77789% | 70,00017% | 4.870 / 3.633 | 407.879 |
| Validation | 200.041 | 22,22211% | 19,99992% | 1.786 / 3.475 | 112.951 |

Validation cold users/items 1.141/45; unknown user events 156.731, unknown item events 61, any unknown 156.754 (preserved). Eligible **606**, relevant pairs 22.789, distinct relevant items 2.560, median relevant count 12, median candidates 3.500, total 2.076.216. Exclusion active users = 1.141 cold + 2 observed no train positive + 37 no val positive + 606 eligible; 4.225 train users have no val events. All 606 have ≥20 candidates. Matches D02 70/20 study. Mapping fingerprints and split checksums differ from primary by design. Processed fingerprint `313dfc44fbd757d900c1692f985f75f613e5a306143615245daf61b4f7ac294c`.

## 6. Fit inputs for all seven methods

| Shared train representation | Primary | Sensitivity |
|---|---:|---:|
| U×I shape | 5.400×3.662 | 4.870×3.633 |
| Explicit CSR nnz | 800.168 | 700.148 |
| Observed CSR nnz | 800.168 | 700.148 |
| Positive CSR nnz | 463.021 | 407.879 |
| Zero-positive users/items | 4 / 193 | 5 / 189 |
| Item genres | 3.662×18 | 3.633×18 |
| User mean-genre profiles | 5.400×18 | 4.870×18 |
| Graph nodes (U+I) / positive edges | 9.062 / 463.021 | 8.503 / 407.879 |

Most Popular counts positive entries per item, ItemCF uses positive sparse columns (explicit rating variant has explicit+observed available), Content builds a user profile by averaging train-positive movie genre indicators, FP-Growth iterates unique positive rows including empty baskets, BPR-MF consumes positive user-item index pairs and complement of train-observed row, EASE consumes binary positive CSR, and LightGCN consumes one edge per train positive with item node offset U. Model implementations and scoring are later tasks. This applies course concepts of data cleaning, dimensional representation, similarity, transaction mining and graph representation to an actual sparse dataset; source theory and methodology links are maintained in [method plan](../docs/04_methods.md) and [references](../docs/11_references.md), especially [Sarwar et al.](https://grouplens.org/site-content/uploads/Item-Based-WWW-2001.pdf), [Rendle et al.](https://proceedings.mlr.press/r7/rendle09a.html), [Steck](https://arxiv.org/abs/1905.03375), and [He et al.](https://arxiv.org/abs/2002.02126). Slide gốc chưa được cung cấp.

Retain zero-positive users/items in common axes (all train observed IDs). Content profiles for no positives are exactly zero; FP-Growth baskets empty; graph isolates explicit; positive popularity zero. A low-rated item is observed, excluded from BPR negative pool and from later candidate sets. Unknown or zero-positive users are outside warm cohort; cold evaluation and common scoring fallback need D04 approval. Zero-positive items remain shared candidates because observed train catalog was approved. Models must report missing score/fallback and may not present untrained embedding scores as valid guidance. No model fit, inverse solve, rule mining, sampling negatives from val/test, or graph training occurred.

## 7. Measured resources and reproducibility

Windows local, Python 3.12.16, NumPy 2.5.5, Pandas 3.1.2, SciPy 1.18.1. Added only SciPy as new direct dependency to optional `pipeline` extra; NumPy/Pandas versions retained. Current lock SHA-256 `f42dc65c73014e6a3ccfa21f8c4da4e6be10f55eced1a92762af853c225e6dad`. No GPU dependencies.

| Measured | Primary | Sensitivity |
|---|---:|---:|
| Verify + load source | 12,966 s | 12,839 s |
| Preparation + independent cohort audit | 5,137 s | 2,244 s |
| Save, verify checksums, roundtrip | 3,919 s | 2,965 s |
| Total first official run | **22,022 s** | **18,048 s** |
| Train CSR explicit+observed+positive buffers | 12,19 MiB | 10,68 MiB |
| Train logical array buffers (ratings, mappings, CSR, activity, content) | 47,93 MiB | 41,99 MiB |
| Evaluation logical array buffers (all saved partitions loaded separately) | 16,88 MiB | 12,26 MiB |
| Stored artifact set including manifest | 13.248.764 B / 12,64 MiB | 10.719.110 B / 10,22 MiB |
| Artifact files (excluding manifest) | 18 | 14 |
| Second full-build verification time | 21,825 s | 18,177 s |

Memory figures are measured `nbytes` of NumPy arrays and CSR data/index/indptr buffers, not peak RSS; Python containers, metadata, intermediate preprocessing and audit allocations are additional. NPZ compression explains storage vs logical buffers. CPU preprocessing only. No dense user-item matrix allocation or model runtime estimates.

Both actual reruns staged fresh artifacts, produced the same mapping/split and every artifact checksum, and reused prior manifest/processed fingerprint exactly (`reused_existing_bundle=true`). No overwrite. Source/code/config/lock fingerprints match current D03 files. Independent raw-text verification read every original row and compared the full tuple to its actual output partition. Primary all 1.000.209 rows match; sensitivity all 900.189 development rows match and 100.020 outside horizon are absent. Additionally verified direct sets for the entire observed/positive CSR, original explicit rating values, every negative pool (5.400 primary and 4.870 sensitivity users), every eligible candidate set, relevant set and prior-observed equivalence. Initial external audit traversed alphabetically sorted manifest keys (test before validation) and was corrected to explicit chronological order; final audit both protocols PASS. All raw source/ZIP digests unchanged.

## 8. Tests / quality / reproduction commands

**65/65 tests PASS** (58 previous + 7 D03 tests with multiple assertions). Ruff PASS, `uv lock --check` (66 resolved packages), `uv sync --locked --check --group dev --extra eda --extra pipeline` (61 checked, no changes), `uv pip check` compatible, `git diff --check` PASS. CI updated to use locked optional pipeline extra; Windows exercised, Linux CI not yet run for unpushed D03.

- Toy cutoffs deliberately tie at rank, ensure complete disjoint chronology, no reorder dependency, sensitivity never has test; mismatch approved cutoff and duplicate source pairs fail.
- Noncontiguous raw IDs, unknown encode -1 and invalid decode rejected; train maps sorted and only train IDs. Test-only IDs/labels and metadata changes leave mapping, matrices, item activity, content profiles and negative pool unchanged.
- Explicit 1–5, observed binary, positive threshold including rating exactly 4, zero-positive rows/items, positive pairs/graph offset, unique baskets and train-only negative pool; unknown held-out rows preserved. Fixture checks that a train low rating and a validation low rating both remove candidates at correct cutoff even if a repeated positive pair appears in the held-out fixture.
- Synthetic official-like ZIP → D01 acquisition → D03 normal pipeline → save/load NPZ/CSR/JSON → candidate and manifest checks. Repeat build and independent output root produce identical artifact fingerprints. Incompatible config preserves prior manifest; delete held-out test artifact and train loader still succeeds while eval loader/whole-bundle verifier fail; altered manifest fingerprint rejected.
- Real MovieLens audit verified expected D02 counts and cutoffs before publishing; independent exact row and set-based checks above. Aggregate outputs contain no individual user histories or IDs. Raw, processed and local temp artifacts are Git-ignored.

```powershell
uv sync --locked --group dev --extra eda --extra pipeline --link-mode copy
uv run --locked python -m movie_rec.data
uv run --locked --extra pipeline python -m movie_rec.data.prepare --protocol warm_topk_v1 --report reports/d03_ml1m_primary.json
uv run --locked --extra pipeline python -m movie_rec.data.prepare --protocol warm_topk_dev70_v1 --report reports/d03_ml1m_sensitivity.json
uv run --locked --extra eda --extra pipeline pytest
uv run --locked --extra eda --extra pipeline ruff check .
uv lock --check
uv sync --locked --check --group dev --extra eda --extra pipeline
git diff --check
```

Executed equivalent `.venv/Scripts/python.exe` and `ruff.exe` after locked sync. Re-run with the same protocol to verify existing processed bundle. For independent output use `--output-root artifacts/d03_reproduction_bundle` (Git-ignored); compare processed, mapping, split and artifact fingerprints. Keep reviewed D02 evidence untouched; reproduce historical D02 on its commit or send exploratory EDA outputs to `artifacts/`. If manifest/source/config/cutoff fails consistency, investigate and retain original directory; no `--force` option.

## 9. D04 Shared Data Contract — review points and limits

- TV2: use `load_evaluation_partition` for mapping/fingerprint, eligible raw user IDs (decode indices), relevant raw item IDs, candidate iteration and stable ties; common scoring contract uses raw IDs according to `Scorer`. Confirm exclusion counts and metric formula with synthetic fixture, full-ranking K=5/10/20, all prior rated items excluded. FP support denominator includes empty train baskets as in D02.
- TV3: use internal `positive_pairs`, sparse matrices, `negative_pool`, graph node offset U and mapping fingerprints; verify symmetric graph, normalization and zero-degree behavior without adding held-out edges. Model artifact must bind to matching prepared protocol/mapping fingerprint. Model fit only receives TrainBundle.
- TV1/team: confirm content profile recipe and genre order, membership handling in model-specific scoring, explicit-rating optional variant as agreed; establish common fallback/missing-score logging and separate cold-start protocol, including metadata as-of availability. D02 selection bias remains limitation; report activity cohorts and uncertainty when actual model metrics become available.
- D04 should add approved shared scorer/train-artifact protocol and evaluator fixture with hand-computed relevant sets, consistency checks across seven adapters and version migration policy. This task prepares data and interfaces for review; full evaluator, model fit/save/load and final D04 contract are outstanding.
- Human–AI verification: AI implemented and checked code, synthetic cases, independent real row/set checks, resource estimates and documentation; TV1 reviews exact split/mapping, explicit-vs-implicit semantics and manifest. TV2/TV3 independently review evaluator and graph/negative assumptions. PM review before merging. Dataset terms and source context in D01/D02 remain applicable.

### Definition of Done

- [x] D01/D02 reviewed and pushed per authorization; D03 branch created from D02 SHA.
- [x] D01 verified, approved cutoff/tie policy and source/config matched D02 audit.
- [x] Deterministic primary and separate development-only sensitivity, raw rows preserved.
- [x] Train-only mappings, unknown flags, explicit/observed/positive sparse representations, content/basket/graph/negative-pool inputs.
- [x] Evaluation candidate/relevant/eligible preparation and full exclusion statistics; 492/990 primary and 606 sensitivity verified.
- [x] Versioned local artifacts and checksums, incompatible/corrupt cases fail safely, roundtrip and rerun verified.
- [x] Tests, Ruff, lock and Git diff checks, actual time/memory/storage measurements, documentation.
- [ ] Independent group D03 acceptance and D04 interface/fallback review; Linux CI verification.

D03 is ready for TV1 acceptance. No D03 commit/push, no merge, no force-push, no training, no 20M acquisition, no test optimization and no D04 implementation.
