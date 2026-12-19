# D04 — Shared Data Contract & Integration Readiness

Ngày 19/12/2026, TV1 đã chấp thuận D03 và yêu cầu triển khai D04. Contract được implement để TV1/TV2/TV3 review. Kết luận **GO có điều kiện cho D05 Data Handover sau nghiệm thu D04**. Contract lock và model development cần review của nhóm.

## 1. Git và provenance

| Task | Branch | Commit SHA |
|---|---|---|
| D01 | `feat/d01-data-acquisition` | `a24f0b20b0ad3ce676c40457c3c24a878820287a` |
| D02 | `feat/d02-exploratory-data-analysis` | `9fa148eafc82d9a55e4d2e54d8ed719888c4e433` |
| D03 | `feat/d03-data-preparation` | `c851da4c48962ad41e9589e60fdd818bae24992a` |
| D04 | `feat/d04-shared-data-contract` | working tree, parent D03 |

D03 pre-flight đạt 65 tests, Ruff lint, Git diff check, lock/dependency checks và đối chiếu checksum dữ liệu. D03 đã commit, push origin và xác minh remote SHA. `main` tại `6dd28b11a287fe65ef5c3949c58dcb047371503d`. D04 để working tree cho TV1 nghiệm thu.

## 2. Contract specification và thay đổi

[Shared Data Contract](../docs/15_shared_data_contract.md) chứa toàn bộ schema, shapes, dtypes, artifact layout/version, policy, lệnh setup và ví dụ code cho từng thành viên. Các thay đổi có tính bổ sung trên schema D03. `TrainBundle` chứa train-only ratings, sparse representations, mapping, popularity, metadata, basket, graph và activity. `EvaluationBundle` là alias của `EvaluationPartition`, reader yêu cầu partition cụ thể. `Recommender` mở rộng `Scorer`; score boundary dùng raw IDs, model có thể dùng contiguous indices nội bộ. Fingerprint checks ngăn kết hợp bundle/model state khác nguồn, version, split hoặc mapping.

Candidate eligibility do protocol quy định. Scoring capability do adapter khai báo, missing keys thể hiện unsupported. Cả 193 zero-positive items của primary vẫn thuộc train catalog; zero-positive user không eligible. Fallback proposed cho TV2 review: lấy supported top-K theo score giảm và raw ID tăng, nối remaining unscored candidates theo train positive count giảm và raw ID tăng. Invalid mapping, NaN, infinity và scoring exception làm evaluation fail. D04 cung cấp audit số fallback, unsupported, users dùng fallback, candidate score coverage và catalog coverage trước/sau fallback. Không có kết quả metric model trong báo cáo này.

BPR-MF và LightGCN dùng chung `NegativeSampler`, chọn rank ngẫu nhiên đồng đều trong unseen train pool và tìm item index tương ứng bằng binary search trên observed row đã sort. Rating thấp vẫn là observed; future positives không dùng để loại negatives. Seed và call order cố định cho tái lập. Empty pool trả mảng rỗng; user không có train positive thì không có pair. Input graph gồm một user-to-item edge/positive, item node offset U. Nền tảng phương pháp và nguồn paper R1/R2/R3/R4/R5/R9 nằm trong [references](../docs/11_references.md) và [method notes](../docs/04_methods.md). D04 kiểm chứng representations, graph/index và sampling boundary.

## 3. Kết quả compatibility trên dữ liệu thực

CLI đọc artifact D03 của hai protocol, xác minh train values, mappings, CSR, feature values, count consistency, graph offsets, seeded sampler và toàn bộ eligible validation candidates/relevant pairs. [JSON kết quả tính trực tiếp](d04_contract_checks.json).

| Kiểm tra | Primary `warm_topk_v1` | Development `warm_topk_dev70_v1` |
|---|---:|---:|
| Train shape U×I | 5,400×3,662 | 4,870×3,633 |
| Train observed interactions | 800,168 | 700,148 |
| Train positives | 463,021 | 407,879 |
| Zero-positive users | 4 | 5 |
| Zero-positive items | 193 | 189 |
| Validation eligible users | 492 | 606 |
| Validation relevant pairs | 12,648 | 22,789 |
| Validation total candidate entries | 1,680,231 | 2,076,216 |

| Method | Input được kiểm chứng | Primary | Development |
|---|---|---|---|
| Most Popular | Positive count axis | PASS — I=3,662 | PASS — I=3,633 |
| ItemCF | Explicit/observed/positive CSR; rating và mask | PASS | PASS |
| Content | Item genre 18 cột, user profile từ positive train | PASS — 3,662×18 và 5,400×18 | PASS — 3,633×18 và 4,870×18 |
| FP-Growth | Baskets theo internal indices, empty basket | PASS — 5,400 baskets, 4 empty | PASS — 4,870 baskets, 5 empty |
| BPR-MF | Train positive pairs và 8 seeded negatives trong smoke sample | PASS — 463,021 pairs | PASS — 407,879 pairs |
| EASE | Input binary canonical CSR | PASS — 5,400×3,662 | PASS — 4,870×3,633 |
| LightGCN | Bipartite edges, item offsets và node counts | PASS — 9,062 nodes, 463,021 edges | PASS — 8,503 nodes, 407,879 edges |

Validation candidates = full train catalog trừ all train observed, relevant = actual held-out positives thuộc candidate set với positive train history. Hai bundle đạt kiểm chứng. Test filtering train+validation được kiểm thử bằng synthetic data. Việc kiểm tra checksum test artifact thật phục vụ integrity; D04 CLI không đọc test labels và không tính test metrics. Graph edges ở đây là một chiều user-to-item; symmetric adjacency thuộc nhiệm vụ LightGCN. Smoke check BPR xác minh sampling seed/pool cho một cặp trên mỗi bundle, bộ unit test kiểm tra thêm empty pool, low rating, zero-positive, invalid pair và sampling without replacement.

## 4. Verification và reproducibility

- `uv lock --check` resolve 66 packages, `uv sync --locked --check --group dev --extra eda --extra pipeline` kiểm tra 61 packages, môi trường đã đồng bộ. `uv pip check` tương thích. Không thay `uv.lock` hoặc `pyproject.toml`.
- `pytest` **86/86 PASS** (9,48 giây), gồm 65 tests D01–D03 và 21 cases D04. Các fixture dùng ZIP, metadata, timestamps và rating toy có dữ liệu tính tay. Các test cũ về bất biến train inputs khi thay test được mở rộng cho popularity và seeded sampler.
- Integration kiểm tra đủ bảy input contracts, train loader khi xóa toàn bộ thư mục test trong fixture, explicit validation/test access, dummy adapter save/load roundtrip, sai fingerprints/schema/model version và wrong dtype dù hashes đã cập nhật. Unit kiểm tra raw ID/candidate/prior/relevant (gồm low rating), zero-positive, negative pool, score support, deterministic ranking, fallback ordering và mẫu số audit. Dummy chỉ sử dụng trạng thái tối thiểu để test API.
- `ruff check .`, format check các file D04 và `git diff --check` đạt. Full-repo format check phát hiện sáu file đã có từ D01/D02/scaffold cần format (`notebooks/ml1m_d02.ipynb`, `data/__main__.py`, `data/acquisition.py`, `data/validation.py`, `evaluation/ranking.py`, `tests/unit/test_data_acquisition.py`). Các file lịch sử được giữ để giới hạn phạm vi task và bảo toàn provenance. CI dùng Ruff lint.
- Tái chạy CLI vào `artifacts/d04_reproduction/contract_checks.json` cho JSON byte-identical. SHA-256 `60bdc67bf2ee5ad182a656ab7a55c366a8c157f91a0cf80a9b746b3ce90a1f3e`.
- Đã đối chiếu toàn bộ manifest, artifact checksums và SHA-256 raw files với D03 reports. Primary processed fingerprint `515f4540dd4f562784b410c8423befa2b8d0a2565d3a4790b35db1795a30cf9c`. Sensitivity `313dfc44fbd757d900c1692f985f75f613e5a306143615245daf61b4f7ac294c`.

Lệnh tái lập trên máy mới xem [D04 contract](../docs/15_shared_data_contract.md#1-chuẩn-bị-local-trên-máy-thành-viên). Thực thi trên Python 3.12.16, NumPy 2.5.5, pandas 3.1.2, SciPy 1.18.1 trong môi trường khóa. Fingerprint và SHA-256 kiểm chứng consistency local; provenance lịch sử lưu tại D03 commit. Artifact D03 gốc được dùng lại. Synthetic independent generation fixture kiểm tra tạo artifact từ đầu và tái lập fingerprint.

## 5. Danh sách file D04

| File | Nội dung |
|---|---|
| `src/movie_rec/contracts.py` | `Recommender`, capability, contract/version metadata, compatibility checks |
| `src/movie_rec/data/preparation.py` | raw-ID accessors, train popularity/catalog, strict mapping, EvaluationBundle alias |
| `src/movie_rec/data/prepared_io.py` | metadata từ manifest, dtype/schema checks, explicit evaluation loader alias |
| `src/movie_rec/data/negative_sampling.py` | train-only lazy seeded sampler |
| `src/movie_rec/data/contract_check.py` | CLI và 7-method input checks |
| `src/movie_rec/evaluation/recommendation.py` | shared score validation, supported-first fallback, diagnostic aggregation |
| `tests/integration/test_prepare_pipeline.py` | synthetic pipeline + contract, artifact/dtype regressions |
| `tests/unit/test_preparation.py` | mở rộng train invariance regression |
| `tests/unit/test_shared_contract.py` | raw-ID, sampler, fallback/error/audit fixtures |
| `docs/15_shared_data_contract.md` | schema, setup, ví dụ TV1/TV2/TV3, review checklists |
| `README.md`, `docs/05_data_pipeline.md`, `docs/06_evaluation.md`, `docs/07_architecture.md`, `docs/08_roles_and_roadmap.md`, `docs/12_decisions.md` | cập nhật cross-reference và status D04 proposal |
| `reports/README.md`, `reports/d04_contract_checks.json`, `reports/d04_integration_readiness.md` | evidence và handover |

## 6. Review, quyết định và limitations

**TV1:** nghiệm thu code và evidence, đối chiếu train-only boundary với D03. TV2/TV3 thực hiện checklist riêng trong [contract](../docs/15_shared_data_contract.md#8-review-trước-d05).

| Mức | Phát hiện / việc cần review |
|---|---|
| Critical | Chưa phát hiện lỗi chặn trong các kiểm tra đã thực thi. |
| High | Review TV2/TV3 và nghiệm thu TV1 còn pending. TV2 cần chấp nhận fallback ordering/denominators và tích hợp metrics khi E01. TV3 cần kiểm chứng capability và graph/sampling boundary khi viết adapter. |
| Medium | `ModelArtifactMetadata` sidecar kiểm tra compatibility, còn serialization model weights, checksums và run manifest phải bổ sung ở nhiệm vụ model. Python interface là contract, không phải filesystem isolation. Primary cohort có selection bias đã ghi D02; cold-start evaluation riêng khi được duyệt. |
| Low | Ruff format tồn tại ở sáu file lịch sử; không phải lint failure. Independent reproduction trên máy TV2/TV3 còn pending. |

AI-assisted work: đề xuất và thực thi interface bổ sung, test fixtures, rank-based sampler và supported-first fallback, kiểm chứng kết quả với dữ liệu thật. TV1 đã duyệt mốc D03 và yêu cầu D04; kết quả kiểm tra D04 là evidence máy local. Human verification về math, test cases, fallback/capability và reproducibility mỗi thành viên vẫn cần thực hiện; chưa ghi nhận TV2/TV3 chấp thuận.

## 7. Definition of Done và GO/NO-GO

- [x] Pre-flight, commit, push D03 và branch D04 từ SHA đã duyệt.
- [x] Shared contract, raw IDs, shared candidates, train-only sampler, zero-positive/missing score và fallback proposal.
- [x] Synthetic fixtures, tests và compatibility smoke checks bảy methods trên cả hai bundle.
- [x] Dependency lock, data integrity, reproducibility checks và docs/team checklist.
- [x] Báo cáo D04 và evidence tổng hợp, dừng tại working tree để review.
- [ ] Nghiệm thu D04 của TV1, review checklist TV2/TV3, quyết định contract lock.

**GO có điều kiện cho D05 Data Handover.** Các input contracts đạt kiểm chứng local và fingerprints đúng với D03. Quyết định khóa contract và bắt đầu D05 thuộc TV1/PM cùng review của TV2/TV3; model implementation, tuning, evaluation metrics/test run, 20M và Streamlit nằm ngoài D04.
