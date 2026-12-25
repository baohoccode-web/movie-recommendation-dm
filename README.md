# Personalized Movie Recommendation

Đồ án môn Khai phá dữ liệu (Data Mining), thực hiện bởi nhóm ba thành viên.

Mục tiêu của nhóm là xây dựng hệ thống gợi ý phim dựa trên lịch sử đánh giá của người dùng, đồng thời so sánh các phương pháp gợi ý trong cùng một điều kiện thực nghiệm. Hệ thống trả về danh sách Top-K phim mà người dùng chưa từng đánh giá trong phần lịch sử được cung cấp.

Ngoài chất lượng xếp hạng, nhóm cũng xem xét độ phủ danh mục phim và chi phí tính toán. Phần demo được triển khai bằng Streamlit để có thể quan sát và so sánh kết quả gợi ý của từng mô hình.

## Dữ liệu và phương pháp đánh giá

Nhóm sử dụng [MovieLens 1M](https://grouplens.org/datasets/movielens/1m/) của GroupLens, gồm 1.000.209 lượt đánh giá từ 6.040 người dùng trên 3.706 phim có ít nhất một lượt đánh giá. Rating có giá trị từ 1 đến 5. Đây là dữ liệu đánh giá phim, không phải lịch sử xem phim thực tế.

Quy trình thực nghiệm:

- Chia dữ liệu theo thời gian trên toàn bộ tập rating, với tỷ lệ train/validation/test là 80/10/10.
- Xem rating từ 4 trở lên là tương tác tích cực; huấn luyện trên train và chọn cấu hình bằng validation trước khi đánh giá trên test.
- Xếp hạng toàn bộ phim ứng viên trong danh mục train, loại những phim người dùng đã đánh giá trước thời điểm đánh giá.
- Đánh giá trên 990 người dùng đủ điều kiện trong tập test, tại K = 5, 10 và 20. Các chỉ số gồm Precision, Recall, NDCG, Coverage và Novelty; NDCG@10 là chỉ số chính.

Xem [giao thức đánh giá](docs/06_evaluation.md) và [quy trình xử lý dữ liệu](docs/05_data_pipeline.md) để biết cách chia tập, tạo tập ứng viên và tránh rò rỉ dữ liệu.

## Kết quả thực nghiệm

Nhóm so sánh tám phương pháp, từ baseline Most Popular tới các mô hình học biểu diễn như BPR-MF và LightGCN. Bảng dưới ghi kết quả trên test tại K = 10.

| Mô hình | Cách tiếp cận | NDCG@10 | Recall@10 |
| --- | --- | ---: | ---: |
| LightGCN | Học embedding trên đồ thị người dùng – phim | **0.243641** | 0.070860 |
| EASE | Học quan hệ giữa các phim bằng mô hình tuyến tính có regularization | 0.241255 | **0.073290** |
| BPR-MF | Phân rã ma trận với hàm mất mát xếp hạng cặp | 0.238540 | 0.067861 |
| UserCF | Gợi ý theo những người dùng có sở thích tương đồng | 0.236302 | 0.065668 |
| ItemCF | Gợi ý theo độ tương đồng giữa các phim | 0.230327 | 0.058589 |
| FP-Growth | Khai thác tập phim thường xuất hiện cùng nhau và luật kết hợp | 0.219152 | 0.054202 |
| Most Popular | Xếp hạng theo số lượt đánh giá tích cực | 0.208176 | 0.055395 |
| Content-based | So khớp thể loại phim với hồ sơ sở thích của người dùng | 0.025734 | 0.004508 |

BPR-MF và LightGCN được chạy với ba seed (42, 123 và 2026); bảng là giá trị trung bình của ba lần chạy đối với hai mô hình này. Sáu phương pháp còn lại là các mô hình xác định, mỗi mô hình có một kết quả test.

LightGCN đạt NDCG@10 cao nhất, nhưng EASE chỉ thấp hơn khoảng 0,0024 điểm và có Recall@10 cao hơn. BPR-MF có độ phủ danh mục rộng hơn cả hai mô hình này tại K = 10. Content-based có độ phủ và novelty cao nhưng chất lượng xếp hạng thấp; phiên bản thực nghiệm chỉ sử dụng thể loại phim làm đặc trưng.

Kết quả mới phản ánh nhóm người dùng đã có lịch sử tương tác (warm-start) trên MovieLens 1M. Nhóm chưa đánh giá cold-start, MovieLens 20M hay kiểm định ý nghĩa thống kê giữa các mô hình.

[Xem toàn bộ kết quả, cấu hình và từng seed](docs/x01_final_results.md) · [Phân tích kết quả và biểu đồ](docs/x02_research_analysis.md) · [Chi tiết các phương pháp](docs/04_methods.md)

## Bắt đầu

### 1. Cài đặt môi trường

Cần Git, Python 3.12 và [uv](https://docs.astral.sh/uv/) (phiên bản đã kiểm tra: 0.13.13).

```bash
git clone https://github.com/baohoccode-web/movie-recommendation-dm.git
cd movie-recommendation-dm
uv sync --locked --group dev --extra pipeline --extra demo
```

### 2. Chuẩn bị dữ liệu và checkpoint

Đọc [điều khoản sử dụng MovieLens 1M và hướng dẫn tải dữ liệu](docs/03_datasets.md) trước khi chạy. Nếu chưa có bộ dữ liệu đã xử lý tương thích, thực hiện từ thư mục gốc của repository:

```bash
uv run --locked --extra pipeline --extra demo python -m movie_rec.data
uv run --locked --extra pipeline --extra demo python -m movie_rec.data.prepare --protocol warm_topk_v1
```

Bộ dữ liệu đã xử lý nằm tại `data/processed/ml1m/warm_topk_v1/`. Nếu đã có bundle khớp fingerprint của benchmark (ghi đầy đủ trong [R01](docs/r01_final_release.md)), có thể dùng lại mà không cần xử lý lại dữ liệu.

Để chạy đầy đủ chức năng gợi ý, cần tám checkpoint validation đã được khóa cho benchmark, cùng config và manifest tương ứng. Giữ nguyên các đường dẫn trong `artifacts/ml1m/warm_topk_v1/` theo [hướng dẫn bàn giao](docs/r01_final_release.md). Checkpoint không được lưu trên GitHub; thành viên nhóm cần nhận bản hợp lệ qua kênh phù hợp với điều khoản dữ liệu.

### 3. Chạy demo

```bash
uv run --locked --extra pipeline --extra demo python scripts/w01_smoke.py
uv run --locked --extra pipeline --extra demo streamlit run apps/streamlit/app.py
```

Mở http://localhost:8501 trên trình duyệt. Demo chạy trên CPU, không cần huấn luyện lại mô hình.

- **Movie Recommendation:** chọn người dùng, mô hình và K để xem danh sách phim gợi ý cùng lịch sử rating trong train.
- **Model Comparison:** so sánh thứ hạng phim của nhiều mô hình trên cùng một người dùng.
- **Benchmark & Analysis:** xem các bảng kết quả thực nghiệm và biểu đồ phân tích. Trang này vẫn đọc được nếu chưa có dataset và checkpoint.

Danh sách gợi ý trong demo chỉ sử dụng lịch sử train, trong khi benchmark test còn loại các phim đã được đánh giá ở validation. Hai mô hình BPR-MF và LightGCN dùng checkpoint seed 42 cho demo; bảng benchmark vẫn thể hiện trung bình ba seed.

## Cấu trúc thư mục

```text
src/movie_rec/
├── data/          # Tải, kiểm tra và tiền xử lý dữ liệu
├── models/        # Cài đặt tám phương pháp gợi ý
├── evaluation/    # Tập ứng viên, xếp hạng và chỉ số đánh giá
├── experiments/   # Quản lý cấu hình và các lần chạy thực nghiệm
└── serving/       # Nạp checkpoint và tạo gợi ý
apps/streamlit/    # Giao diện demo
configs/           # Cấu hình dữ liệu, mô hình và protocol
notebooks/         # Khám phá dữ liệu
scripts/           # Script kiểm tra và phân tích
tests/             # Kiểm thử
reports/           # Báo cáo tổng hợp và biểu đồ
docs/              # Tài liệu kỹ thuật
```

Dữ liệu gốc, dữ liệu đã xử lý, checkpoint và kết quả theo từng người dùng được lưu cục bộ trong `data/` và `artifacts/`, không đưa lên GitHub.

## Tài liệu và tài liệu tham khảo

- [Hướng dẫn bàn giao và tái lập kết quả](docs/r01_final_release.md)
- [Thiết lập môi trường và xử lý lỗi](docs/09_setup.md)
- [Kiến trúc và hợp đồng dữ liệu dùng chung](docs/15_shared_data_contract.md)
- [Tài liệu công thức, triển khai từng mô hình](docs/methods/README.md)
- [Nguồn bài báo và tài liệu tham khảo](docs/11_references.md)
- [Quy trình đóng góp](CONTRIBUTING.md)

Dữ liệu nghiên cứu được cung cấp bởi GroupLens Research. Xem [The MovieLens Datasets: History and Context](https://doi.org/10.1145/2827872) (Harper & Konstan, 2015). Việc sử dụng dữ liệu tuân theo [điều khoản MovieLens 1M](https://files.grouplens.org/datasets/movielens/ml-1m-README.txt).
