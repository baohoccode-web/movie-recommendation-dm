# M06 · LightGCN

**Owner** TV3 · **Model ID** `lightgcn` v1 · **Trạng thái** chờ review.

## Phương pháp

He và cộng sự (2020), *LightGCN: Simplifying and Powering Graph Convolution Network for
Recommendation*, [R4](https://arxiv.org/abs/2002.02126). User và phim là nút, mỗi positive train
là một cạnh hai chiều. A là ma trận kề, D là ma trận bậc.

- Chuẩn hóa: `Â = D^-1/2 A D^-1/2`, không thêm self-loop.
- Lan truyền: `E^(l+1) = Â E^(l)`.
- Vector cuối: trung bình `E^(0) … E^(L)`. Điểm là tích vô hướng.
- Loss, cách lấy j và Adam giống [BPR-MF](bpr.md); phần reg tính trên `E^(0)`.

```text
dựng Â từ train.graph_edges() và chiều ngược lại
mỗi batch: lan truyền L lớp trên toàn đồ thị, lấy trung bình, tính loss BPR, cập nhật E^(0)
sau khi học: lưu vector cuối
```

Đồ thị chỉ dùng train. Nút cô lập có hàng 0. `score` bỏ qua user và phim không có positive train.

## Kiểm thử

`tests/unit/test_latent.py`: Â đối xứng và khớp giá trị tính tay, nút cô lập có hàng 0, lan truyền
khớp phép nhân ma trận đặc, L = 0 cho cùng điểm với BPR-MF, cùng seed cho cùng điểm, checkpoint
khôi phục đúng. Test tích hợp E01 dùng chung với BPR-MF.

## So sánh số lớp trên validation

`warm_topk_v1`, 492 user, seed 42, dim 64, lr 0.005, reg 0.0001, batch 8192, 15 epochs, CPU Linux
máy ảo (mỗi lần chạy 1 luồng, bốn lần chạy song song), PyTorch 2.16.0, ngày 22/12/2026. Không mở test.

| Số lớp | NDCG@10 | Recall@10 | Novelty@10 | Coverage@10 | Train (s) |
|---:|---:|---:|---:|---:|---:|
| 0 (MF) | 0.1324 | 0.0621 | 9.1909 | 0.192 | 29 |
| 1 | 0.1467 | 0.0663 | 9.0196 | 0.155 | 129 |
| 2 | 0.1494 | 0.0671 | 8.8480 | 0.128 | 215 |
| 3 | 0.1515 | 0.0708 | 8.6935 | 0.106 | 281 |

Với cấu hình và seed này, thêm lớp làm NDCG@10 tăng, còn coverage và novelty giảm: gợi ý nghiêng
về phim phổ biến hơn, thời gian train dài hơn. Mức tăng từ 1 lên 3 lớp nhỏ và chỉ có một seed, nên
chưa kết luận số lớp tốt nhất. L = 0 ở đây dùng lr và batch khác cấu hình BPR-MF mặc định.
Cấu hình giữ 2 lớp như đề xuất ban đầu; chọn chính thức ở X01. Bốn lần chạy này và
một lần thử ngắn 3 epochs trước đó (NDCG@10 0.1300) tính vào ngân sách 12 trials.

## Chạy lại

```bash
uv sync --locked --group dev --extra eda --extra pipeline --extra neural
uv run --locked --extra eda --extra pipeline --extra neural python -m movie_rec.evaluation data/processed/ml1m/warm_topk_v1 --model lightgcn
```

Đổi `layers` trong `configs/models/lightgcn.json` để chạy lại bảng trên.

## Hạn chế

Ở pilot ban đầu, một seed, chưa tinh chỉnh dim và reg, chưa chạy GPU hay đo VRAM. Bundle chạy thử có cùng lưu ý
fingerprint như [BPR-MF](bpr.md#hạn-chế).

**AI hỗ trợ:** Claude viết code, test, ghi chú và chạy thử. TV3 và reviewer chưa kiểm tra độc lập.

## Tích hợp PR #11 sau PR #10

Xem [kiểm chứng công thức, shared bundle, fingerprint pilot và full pytest](bpr.md#tích-hợp-pr-11-sau-pr-10). Smoke CPU một epoch trên bundle D03 chính thức đã fit, save/load và đánh giá toàn bộ 492 user validation thành công. [Validation GPU trên D03](bpr.md#validation-gpu-trên-shared-bundle-d03-23122026) đã hoàn thành run `20261223T082930Z-e53551dbc970` với 15 epochs, hai lớp và seed 42 trên RTX 4050. TV3 còn kiểm tra độc lập công thức, test và evidence. Tuning thuộc X01 và serving thuộc W01.

**Trạng thái sau PR #9.** Khi tích hợp PR #11 với main `dbff163`, TV1 xác nhận evidence GPU validation đã được review. Run và cấu hình ở trên được giữ nguyên. PR #11 chờ final merge.
