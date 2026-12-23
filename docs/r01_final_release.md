# R01 · Final release và bàn giao MovieLens 1M

23/12/2026 · **READY FOR FINAL RELEASE** · Source clean clone `7e7b17f63b6abb39156c413388661a145caba5cc` (PR #12 đã merge). Phạm vi release là tám model ML1M, benchmark X01, phân tích X02 và demo W01. Benchmark X01 đã khóa được giữ nguyên theo yêu cầu PM. MovieLens 20M được hoãn.

## 1. Setup từ clean clone

Từ Python 3.12, Git và uv 0.13.13, thực hiện [README quick start](../README.md#bắt-đầu). Hai môi trường đã kiểm tra local trên Windows trong clean clone:

```powershell
# Demo (CPU)
uv sync --locked --group dev --extra pipeline --extra demo
# Phân tích và regression đầy đủ
uv sync --locked --group dev --extra eda --extra pipeline --extra neural --extra demo
```

Nếu gặp lỗi hardlink OneDrive, thêm `--link-mode copy`. Demo chạy với Python 3.12.16, Streamlit 1.69.0, NumPy 2.5.5, Pandas 3.1.2, SciPy 1.18.1, PyArrow 26.0.1. Sau khi thêm extras, Matplotlib 3.11.2 và Torch 2.16.0+cpu dùng được trong môi trường lock trên máy kiểm tra. GPU chỉ cần cho các thí nghiệm huấn luyện lịch sử của X01.

## 2. Shared bundle và checkpoint demo

Mỗi thành viên sử dụng bản nguồn MovieLens 1M đã xác minh trên máy mình theo [D01 và điều khoản dùng dữ liệu](03_datasets.md). Nếu đã có bundle đúng fingerprint, dùng lại. Nếu thiếu, chạy từ root:

```powershell
uv run --locked --extra pipeline --extra demo python -m movie_rec.data
uv run --locked --extra pipeline --extra demo python -m movie_rec.data.prepare --protocol warm_topk_v1
```

Kỳ vọng bundle ở `data/processed/ml1m/warm_topk_v1/`, schema D03/D04, đúng processed fingerprint `515f4540dd4f562784b410c8423befa2b8d0a2565d3a4790b35db1795a30cf9c` và train split fingerprint `9c660c3df74e284309999cbcfe3627bf32d7b472a9b612f28bd433a4cc190c3f` theo X01. Bản R01 đã tạo lại từ source D01 có sẵn trong clean clone, với 800.168 rating train, 5.400 user, 3.662 item catalog, 463.021 positive pairs. D03 chỉ chuẩn bị split/features và audit theo protocol đã duyệt. Với demo, `manifest.json` và thư mục `train/` đủ cho `load_demo_train`.

### Tám checkpoint bàn giao

TV3 hoặc người giữ artifact cung cấp bản checkpoint validation frozen đã được X01-D sử dụng. Giữ nguyên bytes và cây đường dẫn tương đối cho mỗi model:

```text
artifacts/ml1m/warm_topk_v1/<model_id>/<validation_run_id>/
  config.json
  manifest.json
  frozen.json
  checkpoint/                   # toàn bộ file state + model_metadata.json
```

| Model ID | Validation run ID | Seed demo |
|---|---|---|
| `pop` | `20261223T085023Z-f9de5ce303e2` | — |
| `itemcf` | `20261223T085058Z-bb19b00cd28a` | — |
| `content` | `20261223T090833Z-791a1e0fd728` | — |
| `usercf` | `20261223T085221Z-df730bd56809` | — |
| `fpgrowth` | `20261223T090030Z-0e66b6016ba3` | — |
| `ease` | `20261223T090045Z-7cb6966c29ab` | — |
| `bpr` | `20261223T090157Z-a22845154fdb` | 42 |
| `lightgcn` | `20261223T090324Z-d4ecff16d4f2` | 42 |

SHA-256 validation manifest được pin trong [serving/demo.py](../src/movie_rec/serving/demo.py) và [X01 §5](x01_final_results.md#5-run-id-cấu-hình-và-thời-gian-thực-tế). Khi load, API kiểm tra manifest, frozen marker, config hash, seed, bundle metadata và checkpoint inventory. Bản demo cố định seed 42 cho neural model, dùng state NumPy CPU. `MostPopular.load` xác minh positive counts theo API hiện có.

Thành viên nhận checkpoint qua kênh nội bộ phù hợp điều khoản dataset. Một số checkpoint có thể chứa lịch sử positive train. Giữ source data, bundle, weights, per-user output và experiment journal local, ngoài Git và các bản phát hành công khai. Tài liệu, mã nguồn và số liệu tổng hợp đã rà soát nằm trong Git. R01 kiểm chứng sao chép đủ tám checkpoint và metadata giữa hai bản clone trên cùng máy, việc chuyển bản thật sang máy từng thành viên do nhóm thực hiện.

```powershell
uv run --locked --extra pipeline --extra demo python scripts/w01_smoke.py
uv run --locked --extra pipeline --extra demo streamlit run apps/streamlit/app.py
```

Demo hoạt động trên catalog train trừ mọi phim đã rated trong train. Benchmark X01 theo protocol warm test loại cả validation observations. Khi thiếu hoặc sai checkpoint, ứng dụng thông báo đường dẫn/run cần kiểm tra, các model hợp lệ và trang benchmark vẫn sử dụng được. [Hướng dẫn W01](10_demo.md).

## 3. Tái lập X02 từ artifact đã lưu

Giữ nguyên X01 original run directories và journal. Để script X02 chạy trên clone khác, cần có các path tương đối dưới repo root:

- `artifacts/x01-d-20261223/summary.json` (12 test run thành công), giữ `runs.jsonl` của X01-D để truy xuất provenance.
- `artifacts/x01-b-tv23-20261223/trials.jsonl` và `metrics.json` của các validation LightGCN depth L=1/2/3, seed 42 được chỉ ra trong log.
- Mười hai test run và validation run tương ứng theo X01 §5. X02 đọc test `manifest.json`, `metrics.json`, `per_user.parquet`, kích thước `checkpoint/`, validation `manifest.json` và `metrics.json`.
- TrainBundle D04 khớp fingerprint, dùng positive counts để ghép activity cohort.

```powershell
$env:PYTHONIOENCODING = 'utf-8'
uv run --locked --extra pipeline --extra eda python scripts/x02_analysis.py
```

Script xuất bảng Markdown và bốn PNG vào `reports/figures/x02_ml1m/`. Nên replay trong clean clone riêng để đối chiếu với figure đã commit. Các per-user Parquet là metric kết quả lưu sẵn, giữ local và chỉ dùng để tổng hợp. Script kiểm tra manifest fingerprint, hash và cohort 990 user theo K, sau đó tổng hợp mean/SD, coverage, novelty, thời gian, activity và ablation. Quá trình này chỉ đọc kết quả X01, không gọi evaluator hoặc model training/scoring. Xem [X02 §8](x02_research_analysis.md).

## 4. Tổng hợp kết quả và limitations

X01 final test gồm 12 run, 990 eligible warm user, global temporal 80/10/10, positive rating ≥4, K=5/10/20, full ranking và macro metrics theo protocol `warm_topk_v1`. Neural là mean ba seed 42/123/2026. Bảng dưới lấy trực tiếp từ [X01 §2](x01_final_results.md#2-so-sánh-tám-model-trên-test), K=10.

| Model | NDCG@10 | Recall@10 | Coverage sau fallback |
|---|---:|---:|---:|
| LightGCN | 0.243641 | 0.070860 | 0.126161 |
| EASE | 0.241255 | 0.073290 | 0.151283 |
| BPR-MF | 0.238540 | 0.067861 | 0.177863 |
| UserCF | 0.236302 | 0.065668 | 0.094757 |
| ItemCF | 0.230327 | 0.058589 | 0.067176 |
| FP-Growth | 0.219152 | 0.054202 | 0.045603 |
| POP | 0.208176 | 0.055395 | 0.039596 |
| Content | 0.025734 | 0.004508 | 0.179956 |

LightGCN đạt NDCG@10 cao nhất theo mean ba seed, EASE dẫn Recall@10/@20 và NDCG@5/@20. BPR-MF có coverage rộng hơn LightGCN và EASE. Content novelty/coverage cao nhưng relevance thấp. X02 phân tích trade-off, activity cohort, chi phí và stability qua ba seed, depth ablation LightGCN trên validation. Độ lệch chuẩn từng metric neural và số liệu đủ ba K nằm trong X01 để dùng khi trình bày.

Giới hạn của release:

- Warm returning cohort, global temporal split và threshold ≥4 giới hạn phạm vi suy luận. Chưa đánh giá cold-start hoặc khả năng generalize sang dataset khác.
- Ba seed mô tả dao động của neural. Chưa có confidence interval hay kiểm định ý nghĩa thống kê. Khác hyperparameter giữa BPR-MF và LightGCN nên chưa cô lập tác động nhân quả của graph propagation.
- Content dùng genre-only, FP-Growth có score coverage thấp, EASE dùng dense matrix. Coverage/novelty đo catalog/popularity, còn satisfaction và độ đa dạng trong từng danh sách cần evidence riêng. Thời gian đo offline phụ thuộc hardware/config X01.
- MovieLens 20M, head/tail hit theo item và đánh giá cold-item ngoài phạm vi evidence hiện có. Demo sử dụng train-only history và một seed neural để trình diễn, bảng benchmark vẫn giữ toàn bộ kết quả X01.

Tham chiếu công thức, paper, giới hạn đầy đủ và bốn figure trong [X02](x02_research_analysis.md), [method notes](methods/README.md) và [references](11_references.md).

## 5. Đóng góp nhóm

Theo [phân công](08_roles_and_roadmap.md) và evidence của các task đã merge:

| Thành viên | Đóng góp chính |
|---|---|
| TV1 | Data Foundation D01–D05, EDA/temporal split/shared contract, Most Popular, ItemCF, Content, UserCF, validation nhóm TV1 và UI/data/integration W01. |
| TV2 | FP-Growth và EASE, evaluator E01, shared candidate/ranking/fallback và metrics, benchmark charts, X02 cohort/trade-off/limitations. |
| TV3 | BPR-MF và LightGCN, GPU/CPU validation, seed/depth ablation, checkpoint loading và serving inference W01. |
| Cả nhóm/PM | Thiết kế protocol, khóa cấu hình trên validation, X01 final test đã duyệt, review chéo và trình bày nghiên cứu. |

Tên và tỷ lệ đóng góp thực tế do nhóm xác nhận. AI hỗ trợ code, kiểm thử, tổng hợp artifact và tài liệu theo ghi nhận từng task. Human reviewer cần kiểm tra math/evidence, xác nhận đóng góp và phê duyệt release.

## 6. Evidence R01

| Kiểm tra local clean clone | Kết quả |
|---|---|
| Clone main `7e7b17f` và `uv sync --locked` | PASS, môi trường mới với `pipeline + demo` và sau đó đủ bốn extras. |
| D01 revalidation + D03 primary | PASS, fingerprint tái tạo khớp đúng X01. D03 hoàn thành trong 13,0 s trên máy kiểm tra. |
| Bàn giao checkpoint W01 | PASS, copy đúng 8 frozen checkpoints + manifest/config/frozen vào clean clone. Smoke toàn bộ 24 lượt K=5/10/20 với train-only bundle, comparison, cache, lỗi artifact, 24 dòng X01 và 4 ảnh X02. |
| Khởi động demo | PASS, lệnh Streamlit từ lockfile, local health `200 ok`. |
| Replay X02 | PASS, 75/75 dòng bảng khớp tài liệu, 4/4 PNG khớp từng byte và pixel với Git. |
| Final regression | PASS, 601 tests, 2 warning PyTorch sparse CSR, 50,46 s. Lần đầu lỗi quyền Temp mặc định của pytest; chạy lại bộ test đầy đủ với `--basetemp` mới trong `artifacts/` theo D05. |
| Ruff, lock, clean clone Git status | PASS, `ruff check .`, `uv lock --check`, working tree clean sau khi replay X02 và test. |
| GitHub CI main | PASS, [Scaffold checks #51](https://github.com/baohoccode-web/movie-recommendation-dm/actions/runs/51383759256), truy vấn theo đúng HEAD `7e7b17f`. CI của PR bàn giao R01 sẽ được xác nhận trên HEAD của PR trước final merge. |

Lệnh regression đầy đủ đã dùng trên Windows:

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
uv run --locked --extra eda --extra pipeline --extra neural --extra demo pytest -q --basetemp artifacts/r01-pytest-tmp
uv run --locked --extra eda --extra pipeline --extra neural --extra demo ruff check .
uv lock --check
```

Các test ở clean clone dùng nguồn local được cấp quyền, artifact train/model và các metric đã lưu; không chạy lại benchmark X01. R01 không thay đổi dữ liệu hay artifact gốc, model, evaluator, app hoặc lockfile. Chỉ số X01 và hình X02 gốc giữ nguyên trong main. Các bản sao dữ liệu và artifact dùng cho kiểm tra giữ ngoài Git. PM thực hiện review và quyết định final merge/release.
