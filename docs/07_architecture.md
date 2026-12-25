# Kiến trúc hệ thống

Dữ liệu được chuẩn bị một lần và dùng chung cho các mô hình. Evaluator và demo dùng cùng chính sách candidate, ranking và fallback, nhưng đọc những phần dữ liệu khác nhau.

| Thành phần | Trách nhiệm |
| --- | --- |
| `configs/` | Khai báo dataset, protocol, cấu hình mô hình và benchmark. |
| `movie_rec.data` | Tải, xác minh, chia theo thời gian, tạo mapping và bundle. |
| `movie_rec.models` | Cài đặt tám adapter: fit, score, save/load. Không tự chia dữ liệu hay tính metric. |
| `movie_rec.evaluation` | Xây dựng candidate/relevant set, ranking, fallback và metric. |
| `movie_rec.experiments` | Resolve config, quản lý manifest, validation, freeze và test. |
| `movie_rec.serving` | Nạp train bundle và checkpoint đã khóa để inference. |
| `apps/streamlit/` | Giao diện gợi ý, so sánh mô hình và đọc kết quả tổng hợp. |

## Hợp đồng dữ liệu và mô hình

`Recommender` mở rộng `Scorer` với `fit(train)`, `score(user_id, candidate_ids)`, capability và save/load. Sử dụng raw ID ở API công khai, mapping index liên tục ở nội bộ. `model_metadata.json` chứa version và fingerprint để kiểm tra tương thích khi load. Xem [shared data contract](15_shared_data_contract.md).

Evaluator đọc evaluation partition riêng; demo chỉ đọc train và checkpoint. Notebook gọi module từ package, không chứa logic cốt lõi thay cho package.

## Cấu trúc artifact

```text
artifacts/<dataset>/<protocol>/<model>/<run_id>/
  config.json
  manifest.json
  metrics.json
  per_user.parquet
  checkpoint/
  logs/
```

Manifest ghi revision, fingerprint dữ liệu, source/lock hash, seed, device và thời gian. Run validation đã freeze còn có `frozen.json`. Xem [R01](r01_final_release.md) để biết các run chính thức và các file cần bàn giao. Artifact thực nghiệm lưu local; Git chỉ lưu code, config, tài liệu và số liệu tổng hợp đã rà soát.

Mọi thay đổi phá vỡ hợp đồng phải được review và có kiểm thử tích hợp tương ứng.
