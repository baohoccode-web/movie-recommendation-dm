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

Mới chạy một seed, chưa tinh chỉnh dim và reg, chưa chạy GPU. Fingerprint bundle của lần chạy
thử là `791dfbb4…`, khác `515f4540…` của D03, dù Most Popular cho cùng kết quả với E01.
Cần chạy lại trên bundle chung trước X01.

**AI hỗ trợ:** Claude viết code, test, ghi chú và chạy thử. TV3 và reviewer chưa kiểm tra độc lập.
