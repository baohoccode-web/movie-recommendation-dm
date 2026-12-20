# Decision log
| ID | Status | Decision | Rationale |
|---|---|---|---|
| D001 | agreed | 1M primary; 20M independent stretch | stable benchmark + local |
| D002 | agreed | Most Popular + ItemCF, Content, FP-Growth, BPR-MF, EASE, LightGCN | 6 methods + baseline |
| D003 | agreed | 3 members, local-first, AI-assisted not prompt-only | constraints |
| D004 | approved for D03 (TV1) | Top-K K=5/10/20, positive rating>=4, NDCG@10 primary | D02 train threshold sensitivity and approved D03 research design |
| D005 | approved for D03 (TV1) | global temporal 80/10/10, timestamp ties earlier, full ranking, warm returning primary, all-observed train item catalog, exclude all prior ratings, fit train-only, no validation refit | D02 readiness confirmed chronology, 492/990 eligible; selection bias reported and approved scope |
| D006 | proposed | Streamlit demo, Python 3.12/uv | local integration |
| D007 | proposed | roles TV1/2/3 + PM; 12 trials cap; seeds | review workloads |
| D008 | implemented proposal, TV2/TV3 review pending | supported-first ranking, append unscored eligible items by train positive count/raw ID; error for invalid scores; report unsupported/fallback counts and pre/post catalog coverage | fair no-score handling with separate score scales |
| D009 | proposed | main guarded by PR review; no raw data/reuse slides | collaboration |
| D010 | approved for D03 (TV1) | `warm_topk_dev70_v1` sensitivity on fixed development horizon (7/9 train, remainder validation) | approved development-only comparison; test excluded |
| D011 | implemented, D04 review pending | sorted train raw IDs mapped to contiguous indices, unknown sentinel -1, explicit float32 + binary observed/positive CSR, typed NPZ and UTF-8 JSON with fingerprints | preserve explicit/implicit distinction, shared sparse data and reproducible local artifacts |
| D012 | implemented proposal, TV2/TV3 review pending | retain zero-positive train entities; warm users require train positive history; explicit capability for legitimate zero-positive scores; otherwise omit score; cold-start evaluation separate | shared eligible set and accounting; model scores require valid signals |
| D013 | implemented proposal, TV2/TV3 review pending | `shared-data-v1` independent Train/Evaluation readers, raw-ID score boundary, metadata-compatible model artifacts, train-only seeded negative sampler | tested interfaces for seven model inputs; see [D04 contract](15_shared_data_contract.md) |
| D014 | 20/12/2026, TV2 xác nhận cho E01, chờ review độc lập | Novelty từ tùy chọn sang mặc định, Laplace α=1 cố định trên positive counts train, log2, sau fallback, trung bình trên số phim thực trả rồi macro theo user | Giữ phim zero-positive, áp dụng chung 7 phương pháp, không tuning, không đổi NDCG@10 hay split. Xem [kiểm chứng E01](methods/e01.md). |

D03 task approval records TV1's confirmed research design on 19/12/2026. Primary cutoffs are `975768738`, `978133414` UTC Unix seconds; sensitivity start cutoff `974862386` with the same development end. See [D02 readiness](../reports/d02_protocol_readiness.md) and [D03 pipeline](05_data_pipeline.md). D02 historical config and evidence are preserved on commit `9fa148eafc82d9a55e4d2e54d8ed719888c4e433`. D04 team review of interface/fallback remains pending.
New entries: date, author, old/new choice, evidence, impact, approving reviewers. If protocol changes after viewing test, declare new exploratory version (never overwrite previous run).
