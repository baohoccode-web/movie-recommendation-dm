# W01-A · Thiết kế demo Streamlit

23/12/2026 · Thiết kế và bằng chứng W01; đã triển khai và merge trong PR #12. Xem [R01](r01_final_release.md) cho kiểm tra bàn giao cuối.

Demo local MovieLens 1M phục vụ buổi bảo vệ, gồm ba trang. Nguồn sự thật là [D04](15_shared_data_contract.md), [X01 final results](x01_final_results.md) và [X02 research analysis](x02_research_analysis.md). Các mục thiết kế và acceptance dưới đây ghi lại phạm vi W01 đã duyệt.

## 1. Giao diện

Dùng layout rộng, điều hướng ba trang ở sidebar bằng `st.Page` và `st.navigation`. Giao diện tiếng Việt, giữ tên model, metric và tên phim gốc. Mặc định K=10, cho phép chọn K=5/10/20 theo X01. Dùng chung user và K giữa hai trang inference. [Streamlit navigation](https://docs.streamlit.io/develop/concepts/multipage-apps/page-and-navigation).

| Trang | Điều khiển và nội dung |
|---|---|
| **Movie Recommendation** | Chọn raw user ID có ít nhất một positive train rating. Tóm tắt số rating, số rating ≥4 và lịch sử train (tên phim, genre, rating 1–5, thời điểm, mới nhất trước). Chọn một trong tám model và bấm Gợi ý. Hiển thị ranking 1..K, tên phim, genre, nguồn Model/Popularity fallback, run ID và seed của checkpoint neural. |
| **Model Comparison** | Cùng một user và K, chọn từ 2 đến 8 model và bấm So sánh. Hiển thị bảng hợp các Top-K theo raw `item_id`, tên, genre, thứ hạng của từng model (ô trống nếu vắng mặt), số model cùng đề xuất. Lọc phim chung cho tất cả, chung cho một nhóm và riêng từng model. Đánh dấu slot fallback trong danh sách model. |
| **Benchmark & Analysis** | Tóm tắt protocol và kết quả X01 chính thức, bảng metric tại K=5/10/20, bốn biểu đồ X02 kèm phát hiện và giới hạn nghiên cứu (§4). |

Trong hai trang đầu ghi rõ “Gợi ý từ lịch sử train”. Selector dùng `train.mapping.users.raw_ids` và `train.activity["user_positive_count"]` để giới hạn warm user theo đề xuất của W01-A. Metadata phim từ `train.movies`, toàn bộ rating (bao gồm rating thấp) từ `train.ratings`. Ghép theo raw `item_id`. Khi đổi điều khiển, chỉ hiển thị kết quả khớp lựa chọn hiện tại.

## 2. Inference và checkpoint

### Train-only và shared fallback

1. `load_train_bundle(data/processed/ml1m/warm_topk_v1)` cung cấp user, history, catalog, mapping, popularity và metadata. Fingerprint X01 là `515f4540dd4f562784b410c8423befa2b8d0a2565d3a4790b35db1795a30cf9c`.
2. Encode raw user ID thành internal index, kiểm tra user hợp lệ và positive train count > 0. Candidate raw IDs lấy từ `train.mapping.items.decode(train.negative_pool(user_index))`, tương đương catalog train trừ **mọi** phim user đã rating trong train. Giữ zero-positive items trong candidate pool theo D04.
3. Gọi `scorer.score(user_id, candidate_ids)` trên toàn bộ candidate. Dùng lại shared validation của score, capabilities, ranking và fallback. Rank supported theo score giảm, raw item ID tăng khi bằng điểm. Nếu thiếu K, nối item unsupported theo positive train count giảm, raw item ID tăng. Trả tối đa min(K, candidate count), giữ thứ tự và đánh dấu fallback.

`recommend_with_fallback(train, evaluation, scorer, user_id, k)` hiện phụ thuộc `EvaluationBundle` và eligibility có held-out relevant. Thay đổi nhỏ cần duyệt ở `evaluation/recommendation.py` là tách phần kiểm tra score/ranking/fallback thành helper dùng chung, thêm `recommend_from_train(train, scorer, user_id, k) -> RecommendationResult` với candidates ở bước 2 và `partition="demo_train"`. Wrapper evaluation tiếp tục kiểm tra compatibility, eligibility, candidates, K và partition như cũ, rồi gọi cùng helper. Demo hiển thị `item_ids`, `model_items`, `fallback_items`, `candidate_count`. `summarize_fallback` vẫn dành cho evaluation.

Phạm vi đọc khi inference gồm train bundle, config/manifest và checkpoint đã chọn. Demo không chủ động gọi `load_evaluation_bundle`, evaluator, `fit` hoặc tuning. Candidate demo loại rating train. Candidate test X01 còn loại rating validation, nên kết quả một user từ demo cần ghi đúng ngữ cảnh train-only.

### Checkpoint cố định đã được X01 sử dụng

Chọn chính validation checkpoint đã freeze trong X01-C và được X01-D load để final test, theo [X01 §5](x01_final_results.md#5-run-id-cấu-hình-và-thời-gian-thực-tế). Đường dẫn tương đối từ repo root là `artifacts/ml1m/warm_topk_v1/<model_id>/<run_id>/checkpoint/`.

| Model | ID | Run ID | Seed |
|---|---|---|---|
| Most Popular | `pop` | `20261223T085023Z-f9de5ce303e2` | — |
| ItemCF | `itemcf` | `20261223T085058Z-bb19b00cd28a` | — |
| Content | `content` | `20261223T090833Z-791a1e0fd728` | — |
| UserCF | `usercf` | `20261223T085221Z-df730bd56809` | — |
| FP-Growth | `fpgrowth` | `20261223T090030Z-0e66b6016ba3` | — |
| EASE | `ease` | `20261223T090045Z-7cb6966c29ab` | — |
| BPR-MF | `bpr` | `20261223T090157Z-a22845154fdb` | 42 |
| LightGCN | `lightgcn` | `20261223T090324Z-d4ecff16d4f2` | 42 |

Seed 42 cố định cho cả hai neural vì đây là seed chọn hyperparameters ở X01-B, [X01-C](x01_c_final_config.md#1-quyết-định). Checkpoint chứa embedding dùng NumPy CPU cho inference, kể cả checkpoint fit trên GPU. Trang benchmark vẫn biểu diễn đủ ba seed 42/123/2026.

TV3 pin tám run ID, seed và SHA-256 validation manifest tương ứng ở X01 §5 trong serving module. Loader `load_demo_model(train, artifact_root, model_id)` đối chiếu manifest SHA-256 với giá trị đã pin và `frozen.json`, kiểm tra run ID, partition validation, canonical config hash, model/version/seed/data, hash các file checkpoint theo manifest và `ModelArtifactMetadata.load_for_train(...)`. Lấy adapter từ `movie_rec.experiments.runner.MODELS`, gọi `adapter.load(checkpoint_dir, train)`. Chỉ cần phần kiểm tra evidence phục vụ checkpoint vì E01 freeze/runner có kiểm tra môi trường huấn luyện (lock/source hash sẽ thay đổi khi thêm UI). `MostPopular.load` hiện tính lại positive counts để xác minh state như X01.

### Cache và lỗi

- TV1 bọc loader bằng `st.cache_resource` cho train bundle (path, processed fingerprint) và từng model (data fingerprint, model ID, run path, manifest SHA-256). Load theo lựa chọn, tái dùng giữa rerun/hai trang, xem bundle/model là read-only. Khi thay artifact local, restart hoặc clear cache để xác minh lại. [Streamlit caching](https://docs.streamlit.io/develop/concepts/architecture/caching).
- Thiếu hoặc sai fingerprint bundle thì trang inference báo đường dẫn cần chuẩn bị. Thiếu/hỏng checkpoint thì báo tên model, run ID và file cần kiểm tra. Các model còn hợp lệ vẫn sử dụng được. Comparison yêu cầu ít nhất hai model load/score thành công, ghi rõ model nào thiếu và tính số phim chung trên các model thành công. Fallback chỉ áp dụng cho candidate unsupported của model đã load hợp lệ.
- Candidate rỗng hoặc ít hơn K thì hiển thị danh sách tương ứng và số lượng thực tế. Contract score error cần báo lỗi model rõ ràng. Benchmark hoạt động độc lập với train/checkpoint.

## 3. File và phân công triển khai

```text
apps/streamlit/
  app.py                           # TV1 — navigation, UI hai trang inference, data/cache
  benchmark.py                     # TV2 — trang Benchmark & Analysis
src/movie_rec/
  serving/demo.py                  # TV3 — danh sách checkpoint X01, loader và inference
  evaluation/recommendation.py     # TV3 — tách helper fallback dùng chung (file hiện có)
```

| Thành viên | Đầu việc và bàn giao |
|---|---|
| TV1 | Load TrainBundle, hiển thị history và join metadata, UI Recommendation/Comparison, cache và integration. Nhận `Recommender` từ `load_demo_model` và `RecommendationResult` từ serving. |
| TV2 | `render_benchmark()` đọc và kiểm tra evidence tổng hợp X01/X02, hiển thị trực tiếp bốn PNG hiện có, phát hiện và giới hạn. |
| TV3 | Pin và load tám checkpoint, cung cấp `load_demo_model(...)` và `recommend_from_train(...)` qua `serving/demo.py`. Kiểm tra regression của shared fallback và smoke inference. |

TV1 tích hợp từ repo root. Ở bước triển khai thêm dependency `streamlit` vào extra `demo` trong `pyproject.toml`, cập nhật `uv.lock`. Lệnh dự kiến sau khi lock (`pipeline` + `demo`) là `uv run --locked --extra pipeline --extra demo streamlit run apps/streamlit/app.py`. Dữ liệu và artifact giữ local theo quy định repository. Phạm vi chỉ gồm Streamlit, serving và evidence hiện có.

## 4. Benchmark & Analysis (TV2)

Hiển thị bảng tổng hợp [X01 §2](x01_final_results.md#2-so-sánh-tám-model-trên-test) trực tiếp từ Markdown đã có, đủ tám model ở K=5/10/20 với Precision, Recall, NDCG, Novelty (bit), Coverage trước/sau fallback (tỷ lệ). NDCG@10 là metric chính. Ghi rõ final test ML1M, `warm_topk_v1`, global temporal 80/10/10, positive ≥4, n=990, full ranking, 12 run, neural mean ± sample SD từ ba seed. Bảng lấy từ kết quả X01 lưu sẵn, hiển thị thông báo nếu thiếu nguồn.

Hiển thị các figure từ `reports/figures/x02_ml1m/` theo thứ tự trình bày sau, kèm caption và nguồn [X02](x02_research_analysis.md).

| Figure | Phát hiện đáng trình bày |
|---|---|
| `01_ranking.png` | NDCG@10 LightGCN 0,243641, EASE 0,241255, POP 0,208176. EASE dẫn NDCG@5 và @20, Recall@10/@20. |
| `02_tradeoff.png` | BPR-MF coverage@10 17,79% cao nhất nhóm vượt POP về NDCG@10. Content có coverage/novelty cao và relevance thấp. EASE cân bằng tốt trong benchmark. |
| `03_activity.png` | LightGCN dẫn nhóm 1–20 positive train (n=125, NDCG@10 0,301035), EASE dẫn nhóm >100 (n=459, 0,239808). |
| `04_neural.png` | Depth ablation L=1/2/3 trên validation n=492, seed 42. Final test stability trên ba seed, LightGCN có NDCG@10 cao hơn BPR-MF ở cả ba seed. |

Ghi chú evidence mô tả trên warm cohort, chưa có kiểm định ý nghĩa thống kê, cold-start và item-level head/tail chưa được đánh giá. Đọc các giới hạn đầy đủ tại X02. Phần kết quả sử dụng aggregate và figure sẵn có, do đó không cần mở per-user Parquet hoặc evaluation partition trong app.

## 5. Acceptance checks sau khi implementation

- Load đúng cả tám checkpoint với bundle X01, seed neural 42 và inference chạy local CPU. Thử thiếu checkpoint và sai fingerprint, app vẫn mở Benchmark và các model hợp lệ khi thiếu một checkpoint.
- Toy case có rating thấp, tie, unsupported, zero-positive và ít candidate hơn K. Kiểm tra raw-ID, không trùng, không có item đã rated train, fallback đúng thứ tự. Inference chạy chỉ với các file train khi evaluation partitions vắng mặt. Chạy lại các test shared contract/ranking/evaluator liên quan để xác nhận wrapper cũ giữ hành vi.
- Smoke UI trên ML1M với K=5/10/20, mỗi model dùng đúng history và metadata. Đối chiếu một comparison 2 model và một comparison ≥3 model theo raw item IDs, kiểm tra rank và nhóm giao/hợp/riêng. Kiểm tra cache không load lại model khi chỉ đổi user/K, và lỗi model thiếu checkpoint hiển thị rõ.
- Đối chiếu bảng với X01 §2 và đủ bốn figure/caption X02, test launch theo README bằng môi trường đã lock. TV1 review integration, TV2 xác minh benchmark và fallback, TV3 xác minh checkpoint/seed. Chạy pytest/ruff phù hợp và ghi evidence thực, theo [quality gates](13_quality.md).

## 6. W01-B · Implementation và evidence

Demo đã triển khai theo thiết kế được duyệt. [README dự án](../README.md#bắt-đầu) và [R01](r01_final_release.md) có lệnh chạy và smoke test. Trong bảng comparison, thứ hạng để trống nếu phim không được model gợi ý; dấu `*` biểu thị popularity fallback. Dependency `demo` dùng Streamlit 1.69.0 trong `uv.lock`; theme local dùng màu teal và nền sáng để trình chiếu.

```powershell
uv run --locked --extra pipeline --extra demo streamlit run apps/streamlit/app.py
uv run --locked --extra pipeline --extra demo python scripts/w01_smoke.py
```

| Kiểm tra | Kết quả local 23/12/2026 |
|---|---|
| Checkpoint X01 + Movie Recommendation | PASS 8/8 model, 24 lượt K=5/10/20, metadata phim, thứ hạng, candidate train-only, không trùng, prefix nhất quán. Seed 42 cho BPR-MF và LightGCN. |
| Model Comparison | PASS 2 và 3 model, giao/hợp/riêng theo raw item ID, một checkpoint vắng mặt được loại khỏi phép so sánh và có thông báo. |
| Cache và bundle | PASS tái dùng model và TrainBundle khi đổi user/K, báo lỗi checkpoint vắng mặt và fingerprint sai. |
| Benchmark & Analysis | PASS 24 dòng X01 tại 3 K và 4 ảnh X02, mở được khi checkpoint thiếu. |
| Trình duyệt local Edge | PASS khởi động server, click Gợi ý, chuyển Comparison và So sánh, chuyển Benchmark và chọn tab Neural analysis. Kiểm tra layout ở viewport 1600×950. |
| Regression E01/D04/ranking (fixture tổng hợp) | 81 passed. 67 test shared contract, ranking và evaluator, thêm 14 test preparation, metrics và D04 loader khi thiếu test partition. |
| Ruff (file task W01-B) và `uv lock --check` | PASS. |

AI triển khai và chạy evidence local từ contract đã duyệt. TV1/TV2/TV3 review độc lập theo §5 trước khi PM merge. W01-B sử dụng checkpoint frozen, `MostPopular.load` xác minh positive counts theo API có sẵn. Kết quả X01/X02 được đọc từ evidence tổng hợp. Không có benchmark mới hoặc truy cập nhãn test thực tế. Lỗi hardlink OneDrive khi sync dependency được xử lý bằng `--link-mode copy`.

W01 đã merge trong PR #12; kiểm tra lại ở clean clone được ghi trong R01.
