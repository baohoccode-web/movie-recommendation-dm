# Personalized Movie Recommendation — Data Mining
Đồ án nhóm 3 người | MovieLens 1M (benchmark chính), MovieLens 20M (mở rộng).

**Trạng thái** — D01–D04 đã được TV1 phê duyệt kỹ thuật, D05 Data Foundation đã merge qua PR #1. Adapter M01 Most Popular, M02 ItemCF và M07 UserCF đã merge qua PR #2, #4 và #5. M02 Content đã hoàn thành Content-A/B/C, được TV1 duyệt và đang bàn giao qua Content-D. Phạm vi benchmark tám model được TV1 duyệt tại M07-A.2 (D014). E01 đã tích hợp 4/8 adapter, benchmark ranking chính thức chưa hoàn thành. Xem [Decision log](docs/12_decisions.md).

## Mục tiêu
Xếp hạng Top-K phim chưa được người dùng đánh giá, dựa trên lịch sử rating và metadata sẵn có. MovieLens không ghi nhận nhật ký xem thực tế. So sánh bảy phương pháp với Most Popular dưới cùng giao thức, trong đó UserCF và ItemCF đối chiếu hai cách khai thác neighborhood trên positive train.

| ID | Task | Phương pháp | Chủ trì | Trạng thái adapter |
|---|---|---|---|---|
| pop | M01 | Most Popular (baseline) | TV1 | Đã triển khai |
| itemcf | M02 | Item-based CF | TV1 | Đã triển khai |
| content | M02 | Content-based Filtering | TV1 | Đã triển khai, chờ merge review |
| fpgrowth | M03 | Association Rules / FP-Growth | TV2 | Kế hoạch |
| ease | M04 | EASE | TV2 | Kế hoạch |
| bpr | M05 | BPR-MF | TV3 | Kế hoạch |
| lightgcn | M06 | LightGCN | TV3 | Kế hoạch |
| usercf | M07 | User-based CF | TV1 | Đã triển khai |

Danh sách trong `configs/experiments/ml1m_benchmark.json` là phạm vi benchmark dự kiến. [E01](docs/methods/e01.md) đăng ký thực thi POP, ItemCF, Content và UserCF trên D04. [Content và evidence bàn giao](docs/methods/content.md) · [Thiết kế UserCF](docs/methods/usercf.md)

## Bắt đầu
Python 3.12, Git, uv (khuyến nghị). Cài nền tảng và chạy kiểm thử contract:
```bash
uv sync --locked --group dev --extra eda --extra pipeline
uv run --locked --extra eda --extra pipeline pytest
uv run --locked --extra eda --extra pipeline ruff check .
uv run python -m movie_rec
```
Các lệnh trên chỉ kiểm tra scaffold. Để tải và kiểm tra MovieLens 1M, đọc điều khoản GroupLens rồi chạy từ thư mục gốc:

```bash
uv run python -m movie_rec.data
```

Xem [hướng dẫn và báo cáo D01](docs/03_datasets.md#d01--tải-và-xác-minh-movielens-1m). Chốt dependency model sau spike CPU/CUDA trên máy nhóm. Nếu chưa có uv, xem [setup](docs/09_setup.md).

Sau khi D01 đã được xác minh, có thể chạy EDA bằng extra `eda`. CLI kiểm chứng dữ liệu, tính thống kê mô tả và train, khảo sát tính khả thi của split và tạo biểu đồ. Lưu kết quả mới vào thư mục local riêng vì các report D02 đã review là evidence đầu vào cố định của D03.

```bash
uv sync --locked --group dev --extra eda --extra pipeline
uv run --extra eda python -m movie_rec.data.eda_cli --output artifacts/d02_replay
```

Xem [báo cáo D02](reports/d02_ml1m.md), [thống kê JSON](reports/d02_ml1m_summary.json) và [notebook](notebooks/ml1m_d02.ipynb). Kết quả EDA mô tả dữ liệu và khảo sát tính khả thi của protocol đang đề xuất. Chưa có benchmark model hoặc split chính thức.

[D02 final review & protocol readiness](reports/d02_protocol_readiness.md) phân tích tính đại diện của warm validation cohort, lý do loại user và cutoff sensitivity trong development. Đây là bước kiểm chứng lịch sử tùy chọn, thực thi riêng bằng `eda_readiness` (gồm kiểm tra toán học độc lập). CLI EDA hoặc notebook đều tạo được kết quả khảo sát. Khi cần tái lập provenance, dùng branch/commit D02. Lệnh `uv run --locked --extra eda python -m movie_rec.data.eda_readiness --output artifacts/d02_replay/readiness.json` đối chiếu với summary D02 trong `reports/`. D03 dùng lại evidence đã duyệt. Xem [phụ thuộc D03](docs/05_data_pipeline.md#d02-evidence-dependency-s03).

### D03 — Prepare shared data

```bash
uv run --locked --extra pipeline python -m movie_rec.data.prepare --protocol warm_topk_v1
uv run --locked --extra pipeline python -m movie_rec.data.prepare --protocol warm_topk_dev70_v1
```

Chạy sau khi D01 manifest hợp lệ. Lưu local dưới `data/processed/ml1m/<protocol_id>/`; rerun kiểm tra fingerprint và giữ bundle đã xác minh. [Báo cáo D03](reports/d03_pipeline.md) · [schema và loader](docs/05_data_pipeline.md). D02 historical report/provenance thuộc commit `9fa148eafc82d9a55e4d2e54d8ed719888c4e433`; D03 bổ sung trạng thái protocol đã phê duyệt và exact cutoffs.

### D04 — Shared Data Contract

Xem [contract, schema, ví dụ TV1/TV2/TV3 và review checklist](docs/15_shared_data_contract.md) và [báo cáo readiness](reports/d04_integration_readiness.md). Bộ kiểm chứng D04 cho bảy model input ban đầu trên train và validation của hai prepared bundles:

```bash
uv run --locked --extra eda --extra pipeline python -m movie_rec.data.contract_check data/processed/ml1m/warm_topk_v1 data/processed/ml1m/warm_topk_dev70_v1
```

### D05 — Data Foundation handover

[Hướng dẫn và checklist TV1/TV2/TV3](docs/16_data_handover.md) · [Báo cáo clean-environment reproducibility](reports/d05_handover_readiness.md).

## Đọc tài liệu theo thứ tự
1. [Đề tài và phạm vi](docs/01_project_charter.md)
2. [Problem definition và câu hỏi nghiên cứu](docs/02_research_questions.md)
3. [Dataset và quản trị dữ liệu](docs/03_datasets.md)
4. [Phương pháp và literature review](docs/04_methods.md)
5. [EDA, tiền xử lý](docs/05_data_pipeline.md)
6. [Protocol đánh giá](docs/06_evaluation.md)
7. [Kiến trúc và contract](docs/07_architecture.md)
8. [Phân công và kế hoạch](docs/08_roles_and_roadmap.md)
9. [Cài đặt và chạy local](docs/09_setup.md)
10. [Demo](docs/10_demo.md)
11. [Nguồn và đối chiếu slide](docs/11_references.md)
12. [Decision log](docs/12_decisions.md)
13. [Kiểm thử và Definition of Done](docs/13_quality.md)
14. [Mẫu thí nghiệm](docs/14_experiment_template.md)
15. [Shared Data Contract và team handover](docs/15_shared_data_contract.md)
16. [Data Foundation release handover](docs/16_data_handover.md)

## Quy trình nhóm
Không push trực tiếp main sau khi khởi tạo. Tạo nhánh theo task, mở PR, reviewer độc lập thực thi test, PM phê duyệt. Xem [CONTRIBUTING](CONTRIBUTING.md) và [AI rules](AGENTS.md). Không commit dataset, model weights, thông tin cá nhân hoặc file bài giảng; chỉ công bố báo cáo tổng hợp đã rà soát.

## Khung repository
```
configs/                 # dataset, protocol, model defaults, experiments
data/                    # raw/interim/processed: local, ignored
docs/                    # đặc tả nghiên cứu, quyết định, nguồn
src/movie_rec/           # package dùng chung
  data/                  # tải, validate, split, feature
  models/                # 8 phương pháp theo kế hoạch (mỗi module độc lập)
  evaluation/            # candidates, metrics, runner
  experiments/           # orchestrator, manifest, reproducibility
  serving/               # inference & artifact load
apps/streamlit/          # giao diện đọc kết quả và inference
notebooks/               # EDA / phân tích; không là source of truth
scripts/                 # entrypoints mỏng
tests/                   # unit, integration, fixtures
artifacts/               # checkpoint và run output local
reports/                 # bảng tổng hợp, báo cáo, figures
.github/                 # CI và PR template
```
