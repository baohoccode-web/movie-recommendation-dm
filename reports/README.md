# Báo cáo và biểu đồ

Các file tại đây là kết quả tổng hợp đã được ghi nhận trong quá trình thực nghiệm MovieLens 1M, không chứa dữ liệu rating theo từng người dùng.

| Nội dung | Báo cáo / bằng chứng |
| --- | --- |
| Khám phá dữ liệu (D02) | [Báo cáo EDA](d02_ml1m.md), [số liệu tổng hợp](d02_ml1m_summary.json), [đánh giá giao thức](d02_protocol_readiness.md), [audit JSON](d02_protocol_readiness.json) |
| Tiền xử lý (D03) | [Quy trình](d03_pipeline.md), [primary](d03_ml1m_primary.json), [sensitivity](d03_ml1m_sensitivity.json) |
| Hợp đồng dữ liệu (D04) | [Kiểm tra tích hợp](d04_integration_readiness.md), [contract checks](d04_contract_checks.json) |
| Bàn giao dữ liệu (D05) | [Readiness](d05_handover_readiness.md) |
| Benchmark tám mô hình | [Kết quả X01](../docs/x01_final_results.md), [phân tích X02](../docs/x02_research_analysis.md) |

## Biểu đồ

- [figures/d02_ml1m/](figures/d02_ml1m/): 10 hình EDA. Biểu đồ sparsity biểu diễn mật độ tổng hợp trong các block lấy mẫu 20 user × 20 phim.
- [figures/x02_ml1m/](figures/x02_ml1m/): 4 hình từ kết quả X01 đã lưu, được Streamlit đọc trực tiếp. Caption và hướng dẫn tái lập nằm trong [X02](../docs/x02_research_analysis.md).

Hai JSON D02 đã duyệt còn được pipeline D03 dùng để kiểm tra dữ liệu và giao thức; không xóa hoặc sửa tùy ý. Xem [R01](../docs/r01_final_release.md) để tái lập phân tích từ artifact gốc, không cần chạy lại benchmark.
