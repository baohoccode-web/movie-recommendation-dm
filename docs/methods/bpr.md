# M05 · BPR-MF

**Owner** TV3 · **Model ID** `bpr` v1 · **Trạng thái** chờ review.

## Phương pháp

Rendle và cộng sự (2009), *BPR: Bayesian Personalized Ranking from Implicit Feedback*,
[R2](https://proceedings.mlr.press/r7/rendle09a.html). Mỗi user u và phim i có một vector.

- Điểm: `s_ui = p_u · q_i`.
- Loss trung bình trên batch: `-log sigmoid(s_ui - s_uj) + reg/2 · (|p_u|² + |q_i|² + |q_j|²)`.
- i là phim rating ≥ 4 của u trong train. j lấy đều từ phim u chưa từng rating trong train
  bằng `NegativeSampler` của D04, nên phim rating thấp không bị dùng làm j.

```text
khởi tạo vector ~ N(0, 0.1²) theo seed
lặp epochs lần:
    với mỗi user, lấy số phim j bằng số phim đã thích
    xáo trộn các bộ ba (u, i, j), chia batch
    tính loss, cập nhật bằng Adam
lưu vector user và phim
```

Khác bài báo gốc: dùng Adam theo batch thay cho SGD từng mẫu, mỗi epoch duyệt đủ mọi cặp
positive, và không có bias riêng cho phim.

## Triển khai và tích hợp

Phần huấn luyện, chấm điểm và checkpoint nằm trong `models/_latent.py`, dùng chung với LightGCN.
Chỉ `fit` cần PyTorch. Checkpoint là NPZ, nên `load` và `score` chỉ cần NumPy. `score` bỏ qua
user hoặc phim không có positive train vì vector của chúng không được học từ positive;
E01 áp dụng fallback chung. Vector phim zero-positive vẫn có thể bị cập nhật khi làm j.

## Kiểm thử

`tests/unit/test_latent.py`: loss so với phép tính tay, mẫu j không trùng phim đã rating, loss
giảm và xếp đúng phim trên dữ liệu nhỏ, cùng seed trên CPU cho cùng điểm, checkpoint khôi phục
đúng điểm. `tests/integration/test_e01_adapters.py` chạy qua runner E01 bằng dữ liệu tổng hợp.

## Chạy thử trên validation

`warm_topk_v1`, 492 user, seed 42, dim 64, reg 0.0001, batch 2048, CPU Linux máy ảo (2 luồng),
PyTorch 2.16.0, ngày 22/12/2026. Không mở test.

| lr | epochs | NDCG@10 | Recall@10 | Coverage@10 | Train (s) |
|---:|---:|---:|---:|---:|---:|
| 0.001 | 1 | 0.0075 | 0.0031 | 0.615 | 3 |
| 0.001 | 20 | 0.1435 | 0.0640 | 0.144 | 34 |
| 0.001 | 60 | 0.1240 | 0.0640 | 0.229 | 110 |
| 0.005 | 20 | 0.1048 | 0.0531 | 0.279 | 32 |

Most Popular cùng lần chạy: NDCG@10 0.1261. Chọn tạm lr 0.001, 20 epochs. Bốn lần chạy này
tính vào ngân sách 12 trials của X01.

## Chạy lại

```bash
uv sync --locked --group dev --extra eda --extra pipeline --extra neural
uv run --locked --extra eda --extra pipeline --extra neural python -m movie_rec.evaluation data/processed/ml1m/warm_topk_v1 --model bpr
```

## Hạn chế

Ở pilot ban đầu, mới chạy một seed, chưa tinh chỉnh dim và reg, chưa chạy GPU. Fingerprint bundle của lần chạy
thử là `791dfbb4…`, khác `515f4540…` của D03, dù Most Popular cho cùng kết quả với E01.
Cần chạy lại trên bundle chung trước X01.

**AI hỗ trợ:** Claude viết code, test, ghi chú và chạy thử. TV3 và reviewer chưa kiểm tra độc lập.

## Tích hợp PR #11 sau PR #10

Kiểm tra trên main `eca3ab7` cho thấy loss dùng log-sigmoid của hiệu hai tích vô hướng và L2 trên embedding gốc theo batch. `sample_epoch` dùng positive train và `NegativeSampler` D04, loại mọi rating train khỏi pool âm. LightGCN dùng cạnh positive train hai chiều, chuẩn hóa bậc và trung bình các lớp từ 0 đến L. Các test tính tay, xác định seed CPU, L=0, học ranking, round-trip checkpoint và E01 synthetic của cả hai adapter đạt. AI hỗ trợ đối chiếu code và chạy test. TV3 sẽ kiểm tra độc lập công thức, test và evidence pilot sau integration.

**Shared bundle.** Dùng trực tiếp `data/processed/ml1m/warm_topk_v1`, fingerprint D03 `515f4540dd4f562784b410c8423befa2b8d0a2565d3a4790b35db1795a30cf9c`, 5.400 user, 3.662 item, 463.021 cặp positive train và 492 user validation. `runner.resolve` chấp nhận manifest cho cả hai model. Smoke ở Windows, Python 3.12.16, PyTorch 2.16.0+cpu, một luồng OpenBLAS/OMP/MKL, dùng params trong configs model với `epochs=1` khi khởi tạo adapter từ registry. Fit train, kiểm tra loss hữu hạn, save/load và so điểm chính xác cho một user validation, rồi gọi E01 `evaluate` trên toàn bộ 492 user ở K=5/10/20. BPR-MF fit 3,29 s và LightGCN fit 9,97 s; cả hai PASS. Checkpoint tạm được xóa sau smoke; cấu hình pilot giữ nguyên. Đây là kiểm chứng tương thích, không phải kết quả tuning hay benchmark X01.

**Fingerprint pilot.** `processed_fingerprint` hash toàn bộ identity gồm source, config, cutoff, schema, split/mapping fingerprints và inventory artifact theo byte. Revision code và lock hash được lưu trong provenance, không trực tiếp thuộc identity. Cùng số user hoặc cùng điểm POP chưa đủ để xác nhận hai bundle có identity giống nhau. TV1 xác nhận không còn artifacts của pilot `791dfbb4…`, nên không tiếp tục điều tra nguyên nhân. Bảng pilot trước đó giữ nguyên như evidence lịch sử; validation mới dùng shared bundle D03 chính thức.

Full pytest sau integration đạt 604 test (9 test latent và toàn bộ 8 adapter qua E01 synthetic); Ruff và `uv lock --check` đạt. Tuning thuộc X01 và serving thuộc W01. Nhãn test MovieLens không được mở.

### Validation GPU trên shared bundle D03 (23/12/2026)

AI chạy đúng một validation run mỗi model trên revision integration `5115bca9f0db9097384e4cd7525eab274d430045`, fingerprint D03 ở trên, cùng 492 user và K=5/10/20. Dùng params mặc định trong `configs/models/{bpr,lightgcn}.json`, chỉ chọn `device=cuda` tại runtime. Seed 42, dim 64, reg 0.0001; BPR-MF 20 epochs, lr 0.001, batch 2048; LightGCN 15 epochs, lr 0.005, batch 8192, hai lớp. Windows, Python 3.12.16, RTX 4050 Laptop GPU (6 GB), driver 621.47, PyTorch 2.16.0+cu132 (CUDA 13.2), một luồng CPU OpenBLAS/OMP/MKL. Kiểm tra CUDA dense matmul và sparse CSR backward đều đạt trước khi chạy.

| Model | Run ID | NDCG@10 | Recall@10 | Precision@10 | Novelty@10 | Coverage@10 sau fallback | Fit (s) | Evaluation (s) | Peak VRAM cấp phát bởi PyTorch (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BPR-MF | `20261223T082910Z-0d17fc7df95c` | 0.143535 | 0.064007 | 0.125407 | 8.873581 | 0.144457 | 22.06 | 3.13 | 30.63 |
| LightGCN | `20261223T082930Z-e53551dbc970` | 0.149367 | 0.067129 | 0.128659 | 8.848029 | 0.127526 | 11.40 | 3.03 | 93.04 |

Artifacts local của mỗi run tại `artifacts/ml1m/warm_topk_v1/<model_id>/<run_id>/`, gồm `manifest.json`, `config.json`, `metrics.json`, `logs/timing.json`, checkpoint và `per_user.parquet`. E01 `verify_validation` đạt cho cả hai; tập raw user IDs ở mỗi K khớp `eligible_user_ids` của D04 validation. Manifest ghi revision, fingerprint, CUDA/device, phiên bản thư viện runtime, thời gian thực và peak VRAM. Không freeze hoặc mở nhãn test MovieLens.

Để tái lập GPU, dùng wheel Windows chính thức `torch==2.16.0+cu132` từ `https://download.pytorch.org/whl/cu132` và các CUDA runtime theo metadata wheel trong môi trường riêng. Lần này wheel và runtime đặt ở thư mục tạm, thêm các thư mục DLL `nvidia/cu13/bin/x86_64`, `nvidia/cudnn/bin`, `nvidia/cusparselt/bin` vào PATH tiến trình. Gọi E01 `runner.run` trên bundle D03; wrapper runtime chọn `device=cuda` trong config resolved, ghi phiên bản Torch/CUDA và GPU vào environment, ghi `torch.cuda.max_memory_allocated()` vào manifest lúc finish. File config mặc định trên Git giữ nguyên. GPU pilot hoàn thành, evidence chờ TV3 kiểm tra độc lập. Việc chọn cấu hình và so sánh chính thức thuộc X01.

**Trạng thái sau PR #9.** Khi tích hợp PR #11 với main `dbff163`, TV1 xác nhận evidence GPU validation đã được review. Các số liệu, run ID, config và provenance ở trên được giữ nguyên. PR #11 chờ final merge.
