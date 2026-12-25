# Thiết lập môi trường

Dùng Git, Python 3.12 và uv 0.13.13. Các bước clone, cài đặt, chuẩn bị dữ liệu và mở demo nằm trong [README](../README.md#bắt-đầu). Xem [R01](r01_final_release.md) để xác minh phiên bản môi trường và checkpoint.

## Chọn dependency theo công việc

| Extra | Mục đích |
| --- | --- |
| `pipeline` | NumPy, Pandas, SciPy, PyArrow và pipeline dữ liệu |
| `demo` | Streamlit; inference CPU với checkpoint đã lưu |
| `eda` | Notebook và tái lập hình phân tích X02 |
| `neural` | PyTorch cho huấn luyện BPR-MF, LightGCN và test neural |

Demo không cần GPU hoặc extra `neural`. Để chạy bộ regression đầy đủ:

```bash
uv sync --locked --group dev --extra eda --extra pipeline --extra neural --extra demo
uv run --locked --extra eda --extra pipeline --extra neural --extra demo pytest
uv run --locked --extra eda --extra pipeline --extra neural --extra demo ruff check .
uv lock --check
```

## Lỗi thường gặp

- **OneDrive không tạo được hardlink:** thêm `--link-mode copy` vào lệnh `uv sync`, giữ các extra đang dùng.
- **Pytest không có quyền ghi thư mục tạm:** dùng đường dẫn mới dành riêng cho test, ví dụ `--basetemp artifacts/pytest-local`. Pytest có thể xóa nội dung đường dẫn này khi chạy lại.
- **Thiếu bundle hoặc checkpoint:** đối chiếu đường dẫn và fingerprint với [R01](r01_final_release.md), không tạo checkpoint thay thế ngẫu nhiên.

GPU chỉ cần khi tái lập thí nghiệm huấn luyện neural; xem [BPR-MF](methods/bpr.md#validation-gpu-trên-shared-bundle-d03-23122026) và [LightGCN](methods/lightgcn.md) cho môi trường thực nghiệm lịch sử. Không đổi lockfile tùy tiện. Chỉ thực hiện kiểm tra phù hợp với thay đổi theo [quality gates](13_quality.md).
