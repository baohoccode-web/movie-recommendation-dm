# Personalized Movie Recommendation — Data Mining
Đồ án nhóm 3 người | MovieLens 1M (benchmark chính).

Xem [bàn giao R01](docs/r01_final_release.md) để tái lập môi trường, chuẩn bị shared bundle, sử dụng checkpoint và xem kết quả kiểm tra cuối. [Roadmap](docs/08_roles_and_roadmap.md) ghi phân công và trạng thái triển khai.

## Mục tiêu
Xếp hạng Top-K phim chưa được người dùng đánh giá, dựa trên lịch sử rating và metadata sẵn có. MovieLens không ghi nhận nhật ký xem thực tế. So sánh bảy phương pháp với Most Popular dưới cùng giao thức, trong đó UserCF và ItemCF đối chiếu hai cách khai thác neighborhood trên positive train.

Tám phương pháp đã được duyệt gồm Most Popular, ItemCF, Content, FP-Growth, EASE, BPR-MF, LightGCN và UserCF. Xem [phương pháp và phạm vi benchmark](docs/04_methods.md) và [D014](docs/12_decisions.md#d014--m07-scope-and-roadmap-reconciliation).

## Bắt đầu
Python 3.12, Git và uv 0.13.13. Clone main đã merge X01–X02–W01, rồi cài môi trường demo đã khóa.

```bash
git clone https://github.com/baohoccode-web/movie-recommendation-dm.git
cd movie-recommendation-dm
uv sync --locked --group dev --extra pipeline --extra demo
```

Xem [setup](docs/09_setup.md) nếu cần xử lý môi trường (OneDrive có thể cần `--link-mode copy`). Thêm extra `eda` cho script phân tích X02 và `neural` cho bộ regression đầy đủ. Demo sử dụng CPU với checkpoint đã lưu.

### Chuẩn bị dữ liệu khi cần

Dùng lại prepared bundle local tương thích theo [D04](docs/15_shared_data_contract.md#1-chuẩn-bị-local-trên-máy-thành-viên). Nếu chưa có dữ liệu nguồn đã xác minh, đọc [điều khoản và hướng dẫn D01](docs/03_datasets.md#d01--tải-và-xác-minh-movielens-1m), rồi chạy:

```bash
uv run --locked --extra pipeline --extra demo python -m movie_rec.data
```

Nếu chưa có prepared bundle primary tương thích, chạy D03 sau D01:

```bash
uv run --locked --extra pipeline --extra demo python -m movie_rec.data.prepare --protocol warm_topk_v1
```

Kết quả lưu local dưới `data/processed/ml1m/warm_topk_v1/`. Fingerprint phải khớp X01 (`515f4540…cf9c`). D03 sử dụng evidence D02 đã duyệt có sẵn trong repository.

### Chạy demo

Nhận tám checkpoint frozen và metadata tương ứng theo [bàn giao R01](docs/r01_final_release.md#2-shared-bundle-và-checkpoint-demo). Kiểm tra toàn bộ model rồi mở Streamlit.

```bash
uv run --locked --extra pipeline --extra demo python scripts/w01_smoke.py
uv run --locked --extra pipeline --extra demo streamlit run apps/streamlit/app.py
```

Demo gồm Movie Recommendation, Model Comparison và Benchmark & Analysis. BPR-MF và LightGCN dùng seed 42 cho inference. Xem [hướng dẫn demo](apps/streamlit/README.md).

## Kết quả nghiên cứu

Benchmark X01 gồm 12 final test run, tám model và 990 eligible warm user. LightGCN có NDCG@10 cao nhất theo mean ba seed (0,243641). EASE đạt 0,241255 và dẫn Recall@10 (0,073290). POP đạt 0,208176 NDCG@10. Xem [bảng đầy đủ X01](docs/x01_final_results.md) và [phân tích, limitations, bốn biểu đồ X02](docs/x02_research_analysis.md). Final release tái sử dụng kết quả đã khóa, tái lập X02 từ artifact có sẵn và kiểm tra demo. MovieLens 20M nằm ngoài phạm vi release này.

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
17. [R01 final release handover](docs/r01_final_release.md)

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
