# Personalized Movie Recommendation — Data Mining
Đồ án nhóm 3 người | MovieLens 1M (benchmark chính), MovieLens 20M (mở rộng).

**Trạng thái:** Đã audit MovieLens 1M (D01/D02, D02 pending review), chưa huấn luyện và chưa có kết quả benchmark model. Các quyết định được chốt và các giả định cần kiểm chứng được phân biệt tại [Decision log](docs/12_decisions.md).

## Mục tiêu
Xếp hạng Top-K phim chưa được người dùng đánh giá, dựa trên lịch sử rating và metadata sẵn có. MovieLens không ghi nhận nhật ký xem thực tế. So sánh sáu phương pháp với Most Popular dưới cùng giao thức.

| ID | Phương pháp | Chủ trì |
|---|---|---|
| pop | Most Popular (baseline) | TV1 |
| itemcf | Item-based CF | TV1 |
| content | Content-based Filtering | TV1 |
| fpgrowth | Association Rules / FP-Growth | TV2 |
| ease | EASE | TV2 |
| bpr | BPR-MF | TV3 |
| lightgcn | LightGCN | TV3 |

## Bắt đầu
Python 3.12, Git, uv (khuyến nghị). Cài nền tảng và chạy kiểm thử contract:
```bash
uv sync --group dev --extra eda
uv run --extra eda pytest
uv run --extra eda ruff check .
uv run python -m movie_rec
```
Các lệnh trên chỉ kiểm tra scaffold. Để tải và kiểm tra MovieLens 1M, đọc điều khoản GroupLens rồi chạy từ thư mục gốc:

```bash
uv run python -m movie_rec.data
```

Xem [hướng dẫn và báo cáo D01](docs/03_datasets.md#d01--tải-và-xác-minh-movielens-1m). Chốt dependency model sau spike CPU/CUDA trên máy nhóm. Nếu chưa có uv, xem [setup](docs/09_setup.md).

Sau khi D01 đã được xác minh, chạy EDA local bằng extra `eda`:

```bash
uv sync --group dev --extra eda
uv run --extra eda python -m movie_rec.data.eda_cli
uv run --extra eda pytest
```

Xem [báo cáo D02](reports/d02_ml1m.md), [thống kê JSON](reports/d02_ml1m_summary.json) và [notebook](notebooks/ml1m_d02.ipynb). Kết quả EDA mô tả dữ liệu và khảo sát tính khả thi của protocol đang đề xuất. Chưa có benchmark model hoặc split chính thức.

[D02 final review & protocol readiness](reports/d02_protocol_readiness.md) phân tích tính đại diện của warm validation cohort, các lý do loại user, cutoff sensitivity trong development và những quyết định cần human review trước D03. Tái lập bằng `uv run --locked --extra eda python -m movie_rec.data.eda_readiness` sau khi chạy EDA CLI.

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

## Quy trình nhóm
Không push trực tiếp main sau khi khởi tạo. Tạo nhánh theo task, mở PR, reviewer độc lập thực thi test, PM phê duyệt. Xem [CONTRIBUTING](CONTRIBUTING.md) và [AI rules](AGENTS.md). Không commit dataset, model weights, thông tin cá nhân hoặc file bài giảng; chỉ công bố báo cáo tổng hợp đã rà soát.

## Khung repository
```
configs/                 # dataset, protocol, model defaults, experiments
data/                    # raw/interim/processed: local, ignored
docs/                    # đặc tả nghiên cứu, quyết định, nguồn
src/movie_rec/           # package dùng chung
  data/                  # tải, validate, split, feature
  models/                # 7 phương pháp (mỗi module độc lập)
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
