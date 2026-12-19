# D05 — Data Handover & Foundation Release Readiness

TV1 phê duyệt kỹ thuật D04 và yêu cầu D05. Kết luận **GO cho bàn giao và independent review; NO-GO cho merge ngay** vì human acceptance của TV2/TV3 và quyết định merge của PM còn pending.

## Git provenance

| Task | SHA |
|---|---|
| D01 | `a24f0b20b0ad3ce676c40457c3c24a878820287a` |
| D02 | `9fa148eafc82d9a55e4d2e54d8ed719888c4e433` |
| D03 | `c851da4c48962ad41e9589e60fdd818bae24992a` |
| D04 | `cac556808d76fa878fc73d16cd7539c9d0bf2d24` |
| D05 | Commit chứa báo cáo này, branch `feat/d05-data-handover`; exact SHA, PR link và CI của head được ghi vào PR sau push. |

D04 pre-flight 86/86 PASS, Ruff, lock và staged diff check đạt; push đã đối chiếu SHA remote. D05 branch từ D04, main base `6dd28b11a287fe65ef5c3949c58dcb047371503d`. Chuỗi D01–D05 được đưa vào một PR, không có PR tích hợp mở trước đó tại thời điểm kiểm tra. D05 chỉnh tài liệu, không đổi code, configs, lock, candidate policy hoặc schema.

## Clean-environment reproduction

Thực hiện fresh clone trực tiếp từ GitHub vào local ignored directory `artifacts/d05-clean-clone`, checkout đúng SHA D04 đã push. Trước sync, kiểm tra clone sạch và không tồn tại `.venv`, `data/raw`, `data/processed`. Tạo venv mới bằng `uv sync --locked --python 3.12 --group dev --extra eda --extra pipeline`. Windows 11, Python 3.12.16, NumPy 2.5.5, pandas 3.1.2, SciPy 1.18.1. Dùng uv package cache, không dùng venv hay data artifacts của working tree chính.

| Bước | Kết quả quan sát |
|---|---|
| Fresh clone, lock install | PASS |
| Tải archive chính thức, D01 validation | PASS — 1,000,209 ratings; published MD5 và 5 source file checksums khớp |
| Primary preprocessing | PASS — 12.642 s, `reused_existing_bundle=false` |
| Dev sensitivity preprocessing | PASS — 10.391 s, `reused_existing_bundle=false` |
| Public train/validation loader, compatibility 7 methods | PASS trên cả hai bundle |
| Đối chiếu artifact inventories, identity, split/mapping hashes, statistics và raw SHA-256 với D03 | PASS — 18 primary và 14 sensitivity artifacts |
| D04 JSON compatibility regenerated | PASS — SHA-256 giống report D04 |
| Code examples TV1/TV2/TV3 | PASS — 4 Python blocks chạy nguyên văn trong clone |

Lần sync đầu gặp lỗi hardlink của OneDrive (WinError 396), retry với `UV_LINK_MODE=copy`. TLS mặc định gặp lỗi CA; áp dụng certifi bundle từ pip của Python trên máy như hướng dẫn D01, giữ certificate verification và published checksum. Lần pytest đầu gặp Access Denied trên thư mục Temp mặc định (43 fixture setup errors, 43 passed); chạy lại toàn suite với basetemp riêng. Không sửa tests hoặc validation để xử lý các lỗi môi trường này.

Lệnh tái lập: [D04 setup](../docs/15_shared_data_contract.md#1-chuẩn-bị-local-trên-máy-thành-viên) và [D05 handover](../docs/16_data_handover.md). Tại clone, chạy hai `movie_rec.data.prepare` với `--report` lưu dưới `artifacts/`, rồi `movie_rec.data.contract_check` trên hai bundle. So `verify_prepared` với D03 reports (`identity`, `artifacts`, `source_files`, `mapping_fingerprints`, `split_fingerprints`, `processed_fingerprint`, `source_fingerprint`, `partition_counts`, `evaluation`, `train_statistics`); so report compatibility với D04 JSON. Manifest generation provenance và thời gian chạy thuộc lần chạy mới, semantic fingerprint giữ nguyên.

## Dataset fingerprints và contract

| Định danh | SHA-256 |
|---|---|
| Archive MovieLens 1M | `a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20` |
| Source fingerprint | `65a3b6bfaaa40ca59c0177ec66c1d8e57f19acfba0aa69615d74b496ce3ef187` |
| Primary processed fingerprint | `515f4540dd4f562784b410c8423befa2b8d0a2565d3a4790b35db1795a30cf9c` |
| Sensitivity processed fingerprint | `313dfc44fbd757d900c1692f985f75f613e5a306143615245daf61b4f7ac294c` |
| Compatibility report SHA-256 | `60bdc67bf2ee5ad182a656ab7a55c366a8c157f91a0cf80a9b746b3ce90a1f3e` |

Chi tiết per-file hash, mapping, split và cohorts trong [primary D03](d03_ml1m_primary.json), [sensitivity D03](d03_ml1m_sensitivity.json), [D04 JSON](d04_contract_checks.json). Contract `shared-data-v1`; schema `ml1m-prepared-v1`, preprocessing `d03-v1`, mapping `sorted-raw-id-v1`.

## Research policy consistency

Đối chiếu `configs/protocols/warm_topk_v1.json`, `warm_topk_dev70_v1.json`, D03/D04 implementation, [evaluation](../docs/06_evaluation.md) và [contract](../docs/15_shared_data_contract.md).

| Research decision | Evidence |
|---|---|
| 1M; global temporal 80/10/10, timestamp ties earlier | 800,168 / 100,021 / 100,020 actual events, cutoffs 975768738 / 978133414 |
| Development sensitivity fixed horizon | 700,148 / 200,041 events, cutoff 974862386, no test partition |
| Positive threshold >=4 | 463,021 primary train positives, 407,879 sensitivity |
| Warm returning users, full ranking | primary 492 validation eligible, 1,680,231 candidate entries; sensitivity 606, 2,076,216 |
| NDCG@10 primary, K=5/10/20 | config and evaluation spec agree; E01 metrics runner future work |
| Train-only features/popularity and negatives | D04 checks and future-invariance regressions; test filter only prior observed |
| Fallback and zero-positive | supported-first, train positive popularity on remaining candidates, deterministic ties, explicit score capability; 193 items and 4 users retained in primary mapping |
| Artifact versioning | compatible metadata and fingerprint checks, existing format preserved |

Primary selection bias and cold-start limitations remain documented in D02. Only data integrity/feasibility and fixture tests involve test partition; no model/test metric computation.

## Tests, Linux CI and Git audit

- Windows fresh clone full suite 86/86 PASS after moving pytest temp to `artifacts/d05-test-tmp`. Ruff lint and lock/dependency checks passed. D04 push Linux CI [run 50484191008](https://github.com/baohoccode-web/movie-recommendation-dm/actions/runs/50484191008) completed successfully, including locked sync, pytest and Ruff on `ubuntu-latest`. D05 head/PR CI will be verified after push and linked in PR. Full download/preprocessing on Linux remains pending; CI covers synthetic tests and lint.
- Checked history and diff of each D01–D04 commit from main and current D05 changes, tracked path patterns for dataset/checkpoint/credentials and common credential signatures. No such artifacts detected. Synthetic demographic strings exist in tests only; notebook contains zero stored output cells. Reports contain aggregate results/checksums, and data/artifacts directories are Git ignored except their README. Static scan is scoped evidence, not an exhaustive secret audit.
- D04 globally pre-existing formatting debt (six historical files) remains. Ruff lint is the CI requirement. D05 handover doc formatting checked.

## Handover and acceptance

[Short handover with executable examples and checklist](../docs/16_data_handover.md) for TV1 (Most Popular/ItemCF/Content), TV2 (FP-Growth/EASE/evaluation/fallback), TV3 (BPR/LightGCN graph/negative sampler). D04 detailed spec remains reference. Automated checks confirm input compatibility and reproducibility on the machine tested. TV1 technical approval of D04 recorded; TV1 D05 acceptance, TV2/TV3 independent review, PM merge approval remain pending. AI assisted reproduction, documentation and Git audit; human verification of formulas, toy cases and evidence remains in checklist.

**GO for independent review and handover; NO-GO for merge until CI on final PR head and required human approvals are confirmed.** No models, tuning, benchmark/test metrics, 20M or UI work. PR remains open for review.
