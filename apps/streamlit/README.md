# MovieLens 1M · Streamlit demo

Từ repo root, dùng Python 3.12 và môi trường uv đã lock.

```powershell
uv run --locked --extra pipeline --extra demo streamlit run apps/streamlit/app.py
```

Demo chạy CPU, load train bundle `data/processed/ml1m/warm_topk_v1/` và tám checkpoint validation đã freeze trong X01 (§2 của [thiết kế W01](../../docs/10_demo.md)). Hai model neural dùng seed 42. Khi thiếu artifact, kiểm tra đường dẫn local và bản checkpoint đã bàn giao. Benchmark vẫn mở độc lập từ Markdown X01 và PNG X02 hiện có.

Chọn user và Top-K ở sidebar, chọn model rồi bấm Gợi ý hoặc chọn ít nhất hai model để So sánh. Bảng comparison dùng thứ hạng; dấu `*` chỉ slot popularity fallback.

Smoke test local từ root, chỉ dùng train và checkpoint đã chọn.

```powershell
uv run --locked --extra pipeline --extra demo python scripts/w01_smoke.py
```

Nếu uv gặp lỗi OneDrive hardlink, dùng `uv sync --locked --link-mode copy --extra pipeline --extra demo` (thêm các extra khác đang dùng nếu cần giữ môi trường phát triển).
