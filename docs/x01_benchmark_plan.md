# X01-A · Kế hoạch benchmark MovieLens 1M

**Trình PM duyệt** · Mốc main `9d1756c` · 8 adapter E01 đã tích hợp, CI đạt. Áp dụng S01–S05 và [engineering alignment E01](methods/e01.md#yêu-cầu-hiện-hành-trước-x01--engineering-alignment). Kế hoạch này chỉ dành cho benchmark primary; các bước chạy dưới đây thực hiện sau phê duyệt X01-A.

Ghi chú sau release: đây là kế hoạch X01-A tại thời điểm lập. Số lượng 10 run ở các mục lịch sử là lỗi đếm trong kế hoạch (6 deterministic + 2 × 3 seed = 12). X01-C/D đã khóa và đánh giá đủ 12 run; số liệu chính thức nằm trong [X01 final results](x01_final_results.md).

## 1. Bundle và giao thức chung

- Dùng `data/processed/ml1m/warm_topk_v1`, `shared-data-v1`, schema `ml1m-prepared-v1`, preprocessing `d03-v1`, mapping `sorted-raw-id-v1`. Chốt `processed_fingerprint` = `515f4540dd4f562784b410c8423befa2b8d0a2565d3a4790b35db1795a30cf9c` theo [D03 primary report](../reports/d03_ml1m_primary.json) và evidence E01. Train có 800.168 ratings, 5.400 user, 3.662 phim, 463.021 positive pairs. Validation có 492 eligible user và 1.680.231 lượt ứng viên.
- Giữ [D04](15_shared_data_contract.md), [protocol](06_evaluation.md), [config primary](../configs/protocols/warm_topk_v1.json) và [benchmark config](../configs/experiments/ml1m_benchmark.json). Global temporal 80/10/10, cutoffs UTC `975768738`, `978133414`, tie thời gian về partition trước, positive rating ≥ 4. Fit train-only, warm returning users có positive history và relevant eligible item. Full ranking trên toàn bộ catalog train, gồm phim zero-positive, loại mọi rating trước partition kể cả rating thấp. Test loại cả phim đã rating trong validation.
- Giữ K=5/10/20, macro Precision/Recall/NDCG, Novelty (bit, α=1), catalog coverage trước/sau fallback, score coverage, unsupported, fallback theo user/slot, NoRuleRate cho FP-Growth và thời gian/tài nguyên theo E01. Rank supported trước theo score giảm/raw ID tăng, nối unscored theo positive popularity train giảm/raw ID tăng. Chọn cấu hình theo **validation NDCG@10** chưa làm tròn; các metric khác dùng phân tích.
- TV1 xác nhận bundle local khớp fingerprint qua loader D04 ở đầu X01-B, tận dụng bundle có sẵn. Fingerprint trên được chốt từ evidence đã duyệt; tại X01-A sandbox không đọc được manifest local. Nếu có khác biệt, dừng so sánh và dùng đúng bundle D03 đã thống nhất.

## 2. Evidence validation hiện có

Các số dưới đây là preliminary validation, cùng fingerprint D03, 492 user và cấu hình E01; làm tròn 6 chữ số. Dấu `—` biểu thị chưa có số đo ranking trên validation thật. Fit/eval (giây) dùng cho dự toán, lấy từ các lần đo và máy tương ứng.

| Model | Cấu hình pilot | NDCG@10 | Recall@10 | Fit / eval (s) | Evidence và sử dụng |
|---|---|---:|---:|---:|---|
| `pop` v1 | `{}` | 0.126124 | 0.047749 | <0.001 / 5.34 | [E01](methods/e01.md#ghi-nhận-chạy-thử-e01), cùng metric trong pilot FP-Growth và [EASE §18–19](methods/ease.md), run `20261222T124941Z-9611a77af806` đã đối chiếu cohort. Tái sử dụng baseline. |
| `itemcf` v2 | N=50, shrinkage=10 | — | — | 1.35 / — | [M02](methods/itemcf.md), train/smoke và synthetic integration đủ làm evidence kỹ thuật; cần validation đầy đủ. |
| `content` v1 | genres | 0.012741 | 0.006066 | 0.004 / 11.21 | [Content-C](methods/content.md#preliminary-validation-21122026), `20261221T165727Z-932d651ef61b`. Tái sử dụng một cấu hình. |
| `fpgrowth` v2 | s=.05, c=.30, L=2 | 0.125856 | 0.046069 | 2.73 / 2.27 | [M03-D.7](methods/fpgrowth.md), `20261222T045832Z-55336dd34843`, NoRuleRate=0, 2/492 user fallback@10. Tái sử dụng ô pilot. |
| `ease` v1 | λ=500 | 0.136307 | 0.075523 | 1.61 / 6.21 | [M04 §18–19](methods/ease.md), `20261222T124932Z-0daa97274e2c`. Tái sử dụng ô pilot. |
| `bpr` v1 | dim=64, lr=.001, reg=.0001, 20 epochs, batch=2048, seed=42, CUDA | 0.143535 | 0.064007 | 22.06 / 3.13 | [GPU D03](methods/bpr.md#validation-gpu-trên-shared-bundle-d03-23122026), `20261223T082910Z-0d17fc7df95c`. Tái sử dụng ô pilot. |
| `lightgcn` v1 | dim=64, L=2, lr=.005, reg=.0001, 15 epochs, batch=8192, seed=42, CUDA | 0.149367 | 0.067129 | 11.40 / 3.03 | [GPU D03](methods/lightgcn.md), `20261223T082930Z-e53551dbc970`. Tái sử dụng ô pilot. |
| `usercf` v1 | N=50, shrinkage=10, min_support=1 | — | — | 3.15 / — | [M07-D/E](methods/usercf.md), train/smoke và synthetic integration; cần validation đầy đủ. |

**Điều kiện tái sử dụng:** số liệu sáu pilot đủ căn cứ đưa vào bảng ứng viên validation. Owner xác nhận run/config/evidence từ artifact local khi còn giữ được; trước freeze tuân thủ R03/R04. Trong workspace hiện thấy run Content và hai GPU với manifest/config/checkpoint/Parquet; POP, FP-Growth, EASE có evidence trong method notes, owner kiểm tra kho gốc. Các pilot từ revision cũ (GPU ở `5115bca`) dự kiến cần replay đúng cấu hình nếu được chọn làm cấu hình cuối, vì E01 yêu cầu hash source, lock, config và môi trường khớp khi test. Nếu thiếu artifact để xác nhận lựa chọn, chạy ô đó trên main trước khi quyết định. Tận dụng kết quả đã có để tránh chạy lại các ô valid bị loại.

**Evidence chỉ dùng định hướng:** POP dev70 NDCG@10=0.167983 dùng cohort khác. BPR-MF CPU cũ (4 trials, tốt nhất 0.1435 ở 20 epochs/lr=.001) và LightGCN CPU cũ (5 trials, gồm L=0/1/2/3 với NDCG@10 lần lượt 0.1324/0.1467/0.1494/0.1515 và lượt 3 epochs 0.1300) dùng fingerprint `791dfbb4…`, thiếu artifact gốc. Giữ chúng ngoài bảng so sánh chính thức, vẫn trừ 4/5 lượt vào ngân sách theo method notes. Smoke CPU 1 epoch, toy và train-only performance phục vụ tính đúng/chi phí; không dùng để chọn theo NDCG.

## 3. Search space và ngân sách

Tuning một seed 42 đối với hai model stochastic. Model deterministic chạy một lượt mỗi cấu hình, seed=null theo E01. `N` là neighborhood size. Mọi tham số giữ theo [configs/models](../configs/models/) ngoài các giá trị dưới đây. Mỗi model bắt đầu từ default hoặc kết quả pilot hợp lệ đã có.

| Owner / model | Search theo thứ tự ưu tiên | Pilot tính budget + chạy mới + dự phòng | Trần lượt validation tính budget |
|---|---|---|---:|
| TV1 `pop` | Giữ `{}`. | 1 ô đã có + 1 replay | 2 |
| TV1 `content` | Giữ `features=["genres"]` (adapter hiện chỉ hỗ trợ genres). | 1 ô đã có + 1 replay | 2 |
| TV1 `itemcf` | N∈{20,50,100}, shrinkage∈{0,10,50}; block_size=256. 3×3 để khảo sát neighborhood và regularization. | 9 mới | 9 |
| TV1 `usercf` | N∈{20,50,100}, shrinkage∈{0,10,50}; min_support=1, block_size=256. 3×3 cùng ItemCF để đối chiếu hai neighborhood. | 9 mới | 9 |
| TV2 `fpgrowth` | L=2 với s∈{.05,.02,.01}, c∈{.30,.50} (6 ô); thêm (.05,.30,L=3). Tùy thời gian thử thêm (.05,.50,3), (.02,.30,3). | 1 đã có + 6 mới tối thiểu + 2 tùy chọn + 1 replay | 10 |
| TV2 `ease` | λ∈{100,500,1000}. | 1 đã có + 2 mới + 1 replay | 4 |
| TV3 `bpr` | Default CUDA; thử từng thay đổi riêng so default (epochs=10, epochs=30, reg=.001). Tùy thời gian thử dim=32 với các tham số default khác. | 4 CPU cũ + 1 GPU đã có + 3 mới + 1 tùy chọn + 1 replay + 2 seed cuối | 12 |
| TV3 `lightgcn` | Default CUDA; thử L=1,3 (cùng 15 epochs). Tùy thời gian thử 20 epochs tại L tốt nhất trong {1,2,3}. | 5 CPU cũ + 1 GPU đã có + 2 mới + 1 tùy chọn + 1 replay + 2 seed cuối | 12 |

- Chốt theo NDCG@10 lớn nhất trong các ô hợp lệ đã thử. Hòa tuyệt đối: ItemCF/UserCF ưu tiên N nhỏ rồi shrinkage nhỏ; FP-Growth ưu tiên L nhỏ, s lớn, c lớn; EASE ưu tiên λ lớn; neural ưu tiên ít lớp/epochs/dim rồi thứ tự thử. Giữ nguyên tie-break xếp hạng item của E01.
- Ô tùy chọn chỉ chạy khi còn thời gian; ô FP-Growth L=3, s=.01 nằm ngoài kế hoạch vì historical fit ~284 s, 9.24 triệu luật và peak load ~2.07 GiB ([M03 §18](methods/fpgrowth.md)). Ghi lại mọi trial/config/seed, lỗi và lý do bỏ ô. Không điền metric cho trial lỗi. Nếu replay thay đổi NDCG, quyết định lại bằng evidence validation hợp lệ trước freeze, trong ngân sách còn lại.
- Sau khi chốt hyperparameters của mỗi neural model bằng seed 42, chạy thêm đúng hai validation với seed 123 và 2026 cùng hyperparameters (mỗi lượt dành riêng checkpoint); cả ba seed được giữ để báo cáo. Không chọn seed tốt nhất. Trần trên đã tính cả replay và hai seed bổ sung; tối đa **45 lượt validation mới** cho toàn nhóm gồm tùy chọn và dự phòng (41 nếu bỏ các ô tùy chọn). Tính các pilot có dùng/đã được cam kết vào budget; các lần smoke kỹ thuật và kiểm tra POP lặp lại cùng cấu hình không mở rộng search space.

## 4. Triển khai sau approval, freeze và test

**TV1** giữ shared bundle và môi trường, điều phối 4 model của mình. **TV2** chạy FP-Growth/EASE và tổng hợp evidence chung. **TV3** chạy BPR-MF/LightGCN CUDA và ghi device, Torch/CUDA, batch, seed, tài nguyên. **PM** giữ bảng trial/run đã chọn, xác nhận R03/R04, phê duyệt khóa và mở test. Cross-review TV1 → TV3 → TV2 → TV1 theo [roadmap](08_roles_and_roadmap.md); người chạy lưu bằng chứng, reviewer xác nhận lựa chọn và số liệu.

1. X01-B (validation). Dùng checkout main `9d1756c`, Python 3.12, uv lock hiện có, extra `pipeline`; `neural` cho TV3 và GPU setup đã dùng trong [pilot GPU](methods/bpr.md#validation-gpu-trên-shared-bundle-d03-23122026). Chọn máy Core 5 210H/RTX 4050 6 GB làm nơi chạy chính, cùng kho `artifacts/`. Chạy tuần tự để giữ tài nguyên và môi trường ổn định. Mỗi trial, đặt `params` tương ứng trong `configs/models/<model>.json` ở checkout chạy local rồi gọi E01; lưu run path, config hiệu lực, seed, fingerprint, timings và lỗi nếu có. Giữ file cấu hình gốc để phục hồi sau chạy; không sửa protocol hoặc source. GPU dùng `device=cuda`, cùng CUDA environment giữa validation và test.
2. X01-C (chọn/khóa). TV2 tổng hợp bảng validation theo run ID. Với mỗi selected run, gọi `runner.verify_validation`, kiểm tra E01 version/config/environment/fingerprint, đối chiếu tập raw user ID tại mỗi K của `per_user.parquet` với D04 `validation.eligible_user_ids` (R04). Chỉ giữ các run lock-compatible với checkout/môi trường test; replay validation đúng tham số nếu cần theo ngân sách. GPU pilot cũ dùng wrapper metadata CUDA riêng; dùng E01 CLI nguyên bản cho run cuối và ghi Torch/CUDA/VRAM đo được trong experiment note để môi trường E01 nhất quán. PM duyệt danh sách **10 selected run** (6 deterministic, 2 neural × 3 seed) cùng fingerprint, config/seed, run path và experiment hash; sau đó freeze đủ 10 run. Khôi phục chính xác model JSON từ `config.json` của run khi dùng test, gồm `status`, `params` và seed/device.
3. X01-D (test). PM cho phép mở test sau khi đã khóa toàn bộ danh sách, dùng cùng máy/kho artifact chính thức (R03). Mỗi frozen config/seed chạy một lần bằng checkpoint đã khóa, train-only theo E01, giữ kết quả kể cả dưới POP. Run gián đoạn báo PM xử lý cùng evidence; đổi máy/metadata tuning không cấp lượt test mới. Không refit trên validation. TV2 đối chiếu dataset/protocol/fingerprint và tập raw user IDs từng K giữa 10 test run từ Parquet đã có, rồi tổng hợp macro metrics, fallback/NoRuleRate, exclusions và tài nguyên. Báo cáo mean và sample SD trên 3 seed cho neural; deterministic một kết quả. Cohort/error analysis chi tiết thuộc X02.

Các entrypoint E01 có sẵn, thực hiện theo giai đoạn được duyệt từ repo root (ví dụ PowerShell dùng Python của môi trường tương ứng đã sync):

```powershell
$bundle = 'data/processed/ml1m/warm_topk_v1'
$modelId = 'itemcf'
# X01-B, sau khi đặt config trial tương ứng
.venv/Scripts/python.exe -m movie_rec.evaluation $bundle --model $modelId
# X01-C, sau khi chọn và PM duyệt danh sách (thay path bằng run thực tế)
$selectedRun = 'artifacts/ml1m/warm_topk_v1/itemcf/<run-id>'
.venv/Scripts/python.exe -m movie_rec.evaluation $selectedRun --freeze
# X01-D, sau khi PM cấp quyền test, đặt đúng model config của run đã khóa
.venv/Scripts/python.exe -m movie_rec.evaluation $bundle --model $modelId --test-from $selectedRun
```

Giữ config/metrics/manifest/checkpoint/per_user/timing/frozen tại kho local; chỉ chia sẻ số tổng hợp đã review. Ghi theo [experiment template](14_experiment_template.md), gồm hardware, dependency lock, command, AI hỗ trợ và human verification. Không cần framework, schema hay hardening mới theo E01.

## 5. Dự toán và mốc hoàn thành

Tham chiếu máy nhóm đã dùng trong [setup](09_setup.md) và method notes (RAM vật lý khoảng 16 GiB, GPU 6 GiB). Tài nguyên máy các TV khác chưa chốt. Dự toán gồm startup/load/save và khoảng đệm, giả định môi trường CUDA/pipeline và bundle đã có, chạy tuần tự; hiệu chỉnh theo trial đầu sau approval.

| Công việc / ngân sách máy | Thời gian dự kiến |
|---|---:|
| TV1, tối đa 20 lượt mới CPU (ItemCF/UserCF fit ~1.35/3.15 s; ranking 492 user) | 5–10 phút |
| TV2, tối đa 12 lượt mới CPU (EASE ~107 MB/checkpoint; FP-Growth L=2 fit ~3–8 s; L=3 s=.05 ~17 s, s=.02 ~96 s trước eval/save) | 5–15 phút |
| TV3, tối đa 13 lượt mới GPU kể cả 4 seed bổ sung và hai replay; pilot fit+eval ~25/14 s | 5–12 phút |
| 10 lượt test đã khóa, load checkpoint, full ranking (cohort test theo aggregate D03 ~2 lần validation) | 3–8 phút |

Ngân sách máy khoảng **20–45 phút** tuần tự, dự phòng đến 60 phút nếu FP-Growth/CPU scoring chậm; dành khoảng 1–2 giờ làm việc cả nhóm cho chuẩn bị, review, freeze và tổng hợp. Dự trù 3 GB trống cho run/checkpoint và khoảng 4 GB RAM khả dụng khi chạy tuần tự (kiểm tra trước FP-Growth, EASE), GPU pilot peak PyTorch 31/93 MiB, áp dụng giới hạn tài nguyên FP-Growth đã ghi ở method note khi cần. Ưu tiên các ô L=2 và các ô neural chính trước, bỏ ô tùy chọn nếu sắp hết ngân sách; chất lượng validation không là cổng bắt buộc vượt POP.

X01 hoàn thành khi đủ manifest validation, 10 frozen run được PM duyệt, 10 test run duy nhất trên cùng bundle, bảng so sánh tám model và hồ sơ tái lập. Tại X01-A, các bước X01-B/C/D còn chờ phê duyệt. AI tổng hợp evidence và đề xuất lưới, seed, phân công và ngân sách; PM/nhóm xác nhận kế hoạch và kiểm tra evidence ở các bước tương ứng.

**READY FOR X01 PLAN APPROVAL**
