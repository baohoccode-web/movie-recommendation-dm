# Personalized Movie Recommendation — Data Mining
Đồ án nhóm 3 người | MovieLens 1M (benchmark chính), MovieLens 20M (mở rộng).

Xem [Roadmap](docs/08_roles_and_roadmap.md) để theo dõi phân công, trạng thái triển khai và các milestone còn lại.

## Mục tiêu
Xếp hạng Top-K phim chưa được người dùng đánh giá, dựa trên lịch sử rating và metadata sẵn có. MovieLens không ghi nhận nhật ký xem thực tế. So sánh bảy phương pháp với Most Popular dưới cùng giao thức, trong đó UserCF và ItemCF đối chiếu hai cách khai thác neighborhood trên positive train.

Tám phương pháp đã được duyệt gồm Most Popular, ItemCF, Content, FP-Growth, EASE, BPR-MF, LightGCN và UserCF. Xem [phương pháp và phạm vi benchmark](docs/04_methods.md) và [D014](docs/12_decisions.md#d014--m07-scope-and-roadmap-reconciliation).

## Bắt đầu
Python 3.12, Git và uv (khuyến nghị). Từ thư mục gốc, cài môi trường đã khóa và kiểm tra package.
```bash
uv sync --locked --group dev --extra eda --extra pipeline
uv run --locked python -m movie_rec
```

Xem [setup](docs/09_setup.md) khi cần xử lý môi trường. Thêm extra `neural` khi huấn luyện BPR-MF/LightGCN hoặc chạy full pytest. Chạy kiểm thử phù hợp với task theo [quality gates](docs/13_quality.md).

### Chuẩn bị dữ liệu khi cần

Dùng lại prepared bundle local tương thích theo [D04](docs/15_shared_data_contract.md#1-chuẩn-bị-local-trên-máy-thành-viên). Nếu chưa có dữ liệu nguồn đã xác minh, đọc [điều khoản và hướng dẫn D01](docs/03_datasets.md#d01--tải-và-xác-minh-movielens-1m), rồi chạy:

```bash
uv run python -m movie_rec.data
```

Nếu chưa có prepared bundle primary tương thích, chạy D03 sau D01:

```bash
uv run --locked --extra pipeline python -m movie_rec.data.prepare --protocol warm_topk_v1
```

Kết quả lưu local dưới `data/processed/ml1m/<protocol_id>/`. Xem [data pipeline](docs/05_data_pipeline.md) để chuẩn bị sensitivity dev70, chạy EDA tùy chọn hoặc tái lập audit D02; sử dụng evidence D02 đã duyệt cho D03.

### Chạy thử trên validation

Ví dụ chạy Most Popular với bundle primary đã chuẩn bị, khi task cần thực hiện preliminary validation.

```bash
uv run --locked --extra pipeline python -m movie_rec.evaluation data/processed/ml1m/warm_topk_v1 --model pop
```

Xem [E01](docs/methods/e01.md) để chạy các adapter đã đăng ký. Chỉ thực hiện test chính thức trong X01 sau khi cấu hình được khóa và PM phê duyệt theo [giao thức đánh giá](docs/06_evaluation.md).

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

[Method notes và evidence triển khai](docs/methods/README.md) chứa công thức, cấu hình, kết quả và ghi chú từng adapter.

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
