# Decision log

Statuses record the decisions and reviews at their respective milestones. See the [roadmap](08_roles_and_roadmap.md#current-implementation-status) for current implementation status.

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
| D014 | approved (TV1, M07-A.2, 21/12/2026) | Extend D002 to seven personalized methods + Most Popular (eight models). Add M07 User-based CF (`usercf`, TV1). Preserve M03 FP-Growth (TV2), all seven original IDs and assignments, D04 contracts and evaluation protocol. | UserCF vs ItemCF provides a user/item neighborhood comparison under common conditions. Evidence from M03-A and M03-A.1 accepted for M07. |
| D015 | 20/12/2026, TV2 xác nhận cho E01; TV1 duyệt tích hợp 21/12/2026 | Novelty từ tùy chọn sang mặc định, Laplace α=1 cố định trên positive counts train, log2, sau fallback, trung bình trên số phim thực trả rồi macro theo user | Giữ phim zero-positive, áp dụng chung 8 phương pháp, không tuning, không đổi NDCG@10 hay split. Xem [kiểm chứng E01](methods/e01.md). |

D03 task approval records TV1's confirmed research design on 19/12/2026. Primary cutoffs are `975768738`, `978133414` UTC Unix seconds; sensitivity start cutoff `974862386` with the same development end. See [D02 readiness](../reports/d02_protocol_readiness.md) and [D03 pipeline](05_data_pipeline.md). D02 historical config and evidence are preserved on commit `9fa148eafc82d9a55e4d2e54d8ed719888c4e433`. D04 team review of interface/fallback remains pending.
New entries: date, author, old/new choice, evidence, impact, approving reviewers. If protocol changes after viewing test, declare new exploratory version (never overwrite previous run).

### D014 — M07 scope and roadmap reconciliation

Historical record at M07-A.2, before the subsequent adapter and E01 merges.

21/12/2026, TV1 approval supplied in M07-A.2. AI-assisted documentation records the approved scope extension of D002. M03-A design and M03-A.1 roadmap audit are historical evidence accepted by TV1. The revised roadmap retains the original seven benchmark methods and adds M07 UserCF (TV1, model ID `usercf`). X01 depends on the completed M01–M07 tasks and E01. Existing D01–D05 evidence and D04 interface versions are preserved. UserCF pilot defaults remain K=50, lambda=10, minimum support=1 and block_size=256, with CPU sparse CSR, binary cosine, co-positive shrinkage and similarity-weighted sum.

After preflight fetch, main is `e235b20729439e0fff1be86a4c36388aae48edf1` and E01 is unchanged at `be13a3f1feb54a009cfebb0ee5601d5bb2209fe7` on `origin/feat/e01-evaluation-pipeline`, unmerged. The planned benchmark JSON membership can list all eight models independently of executable adapters. E01 `runner.py` lines 22 and 25–33 require runtime `MODELS` membership as well as benchmark membership before loading model config (lines 63–65). The CLI obtains choices from `MODELS`. Add `usercf` to the planned list now and defer actual adapter/config development to M07-B and executable E01 registration to M07-D/E, after implementation and independent correctness audit. TV2/E01 integration stays pending. The same ML-1M protocol, cohort, candidate filtering, metrics, fallback, validation selection and shared tuning budget apply. Test remains reserved for frozen final evaluation.

AI assistance recorded repository preflight, registration safety inspection and scope documentation. TV1 has approved D014 and the provisional design. TV1 approval of the reconciled deliverable is required before M07-B.

### S01–S04 — Engineering simplification

TV1 approved the following maintenance decisions on `refactor/simplify-tv1`. D014, D04 and the E01 evaluation protocol continue to apply.

- S01 and S02 — direct checkpoint writes for [UserCF](methods/usercf.md#s01--checkpoint-simplification) and [ItemCF](methods/itemcf.md#s02--đơn-giản-hóa-checkpoint), compatible with the existing formats.
- S03 — routine EDA and extended historical verification remain separate. See [D02 evidence dependency](05_data_pipeline.md#d02-evidence-dependency-s03).
- S04 — skip extended cohort profiles during preparation and retain the approved D02 evidence checks. See [data preparation simplification](05_data_pipeline.md#s04--data-preparation-simplification).

S05 consolidates active guidance in the [README](../README.md), [roadmap](08_roles_and_roadmap.md#current-implementation-status), [method notes](methods/README.md) and [quality gates](13_quality.md), retaining historical evidence. TV1 approved S01–S05, merged via PR #9 at `dbff163`.
