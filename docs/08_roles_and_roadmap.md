# Roles, ownership & roadmap
TV1/TV2/TV3 là ký hiệu phân công; tên và đóng góp thực tế do nhóm xác nhận. PM là vai trò kiêm nhiệm. Không lấy số model làm thước đo workload.
| Vai trò | Chính | Phụ / review | Sản phẩm |
|---|---|---|---|
| TV1 Data & similarity | data ingestion, EDA, common split, Most Popular, ItemCF, Content, UserCF | review UI data/inference; clustering analysis | manifest + 4 adapters + data tests |
| TV2 Patterns & evaluation | FP-Growth, EASE, candidate builder/evaluator, score aggregation | review TV1 split; report plots | 2 adapters + evaluator + benchmark report |
| TV3 Latent & graph | BPR-MF, LightGCN, GPU/CPU runs, checkpoint loading convention | review numerical tests/graph; inference service | 2 adapters + ablation + serving |
| PM (kiêm) | priority, scope, decision log, PR merge/release | ensure independent review, prevent leakage | frozen protocol and final integration |
| Cả nhóm | paper notes, tests, report/demo | cross-review | reproducible deliverables |

## Kế hoạch và phạm vi công việc ban đầu
| Task | Owner | Depends | Acceptance |
|---|---|---|---|
| P00 lock requirements/roles/deadline | PM+all | none | quyết định được ký nhận |
| D01 dataset acquire + license/checksum | TV1 | P00 | source manifest |
| D02 EDA + protocol readiness | TV1 | D01 | counts, feasibility, no leakage checks |
| D03 unified data preparation | TV1 | approved D02 | processed primary/sensitivity manifests, mappings, sparse artifacts, fixtures |
| D04 Shared Data Contract | TV1 + TV2 + TV3 | D03 review | agree bundle interface, candidate/fallback semantics, graph/index contract |
| D05 Data Handover | TV1 + TV2 + TV3 | D04 acceptance | independent contract/fixture review and shared data handover |
| E01 evaluator candidates/metrics | TV2 | D04 fixture (start parallel after D03 draft) | toy hand-check + full-ranking test |
| M01 POP baseline | TV1 | D04,E01 | reproducible smoke run |
| M02 ItemCF + content | TV1 | D04,E01 | score/fixture + tuning notes |
| M03 FP-Growth | TV2 | D04,E01 | rules, coverage/fallback + test |
| M04 EASE | TV2 | D04,E01 | numerical tests + RAM |
| M05 BPR-MF | TV3 | D04,E01 | deterministic CPU smoke and GPU pilot |
| M06 LightGCN | TV3 | M05,D04,E01 | sparse adjacency tests, depth ablation |
| M07 UserCF | TV1 | D04 (fit/score), E01 (benchmark integration) | Historical completed milestones: M07-A.2 scope/design reconciliation, M07-B adapter/tests, M07-C independent audit, M07-D performance/checkpoint/integration, M07-E release handover |
| X01 tune+lock config+run test | all | M01–M07, E01 | shared frozen protocol/results for eight models |
| X02 cohort/error analysis | TV2+all | X01 | charts + limitations |
| W01 Streamlit demo | TV1 UI, TV3 serving, TV2 charts | E01 first, X01 final | no fake outputs/missing artifact graceful |
| X03 20M extension | all | X01 | Deferred, outside final ML1M release scope |
| R01 final report/reproduce/release | PM+all | X01,X02,W01 | clean-clone locked setup, D03 bundle, X02 replay, W01 smoke, regression and CI |

## Development stages for remaining model adapters

Apply these stages to unfinished algorithm work under M01–M07, alongside the task-specific acceptance criteria above and [AGENTS.md](../AGENTS.md). Completed milestones and their evidence remain valid.

- **A — Research and Design:** Understand the agreed method, consult sufficient credible references, define its mathematical formulation, select a reasonable implementation and configuration, and identify essential acceptance criteria.
- **B — Implementation and Correctness:** Implement the method simply and readably, test mathematical correctness, important edge cases and normal usage, and fix material defects.
- **C — Integration and Evaluation:** Verify D04 compatibility, integrate with E01 where applicable, test checkpoint save/load in normal intended usage, and measure performance sufficiently for MovieLens 1M. Run preliminary validation when appropriate and authorized. Preserve the official X01 protocol and reserve test evaluation for the frozen final experiments.
- **D — Release and Handover:** Run appropriate final regression checks, document the method, results, limitations and reproduction instructions, commit changes, open a PR, verify CI, and request PM merge review. Follow the [quality gates](13_quality.md) and [contribution workflow](../CONTRIBUTING.md).

Additional audit, security-hardening, scalability or optimization milestones are conditional on concrete project needs. Record worthwhile non-blocking improvements briefly and continue. The R01 clean-clone reproduction is a final project deliverable.

## Milestones (relative, không giả định deadline)

### Current implementation status

Tình trạng theo lịch sử merge trong repository, gồm PR #13 bàn giao R01, và registry E01. Phạm vi tám model theo [D014](12_decisions.md#d014--m07-scope-and-roadmap-reconciliation).

| Task | Trạng thái |
|---|---|
| D01–D05 | Data Foundation đã merge (PR #1), D01–D04 được TV1 phê duyệt kỹ thuật. Dùng lại bundle tương thích theo [D04](15_shared_data_contract.md). |
| E01 | Đã merge (PR #3), tích hợp đủ 8/8 adapter sau PR #11, gồm NoRuleRate cho FP-Growth. Xem [yêu cầu hiện hành trước X01](methods/e01.md#yêu-cầu-hiện-hành-trước-x01--engineering-alignment). |
| M01 `pop` | Đã triển khai, merge PR #2 và đăng ký E01. [Evidence](methods/pop.md) |
| M02 `itemcf` | Đã triển khai, merge PR #4 và đăng ký E01. [Evidence](methods/itemcf.md) |
| M02 `content` | Content-A/B/C được TV1 duyệt, Content-D đã bàn giao, merge PR #7 và đăng ký E01. [Evidence](methods/content.md) |
| M07 `usercf` | Đã triển khai, merge PR #5 và đăng ký E01. [Evidence](methods/usercf.md) |
| M03 `fpgrowth` | FP-Growth v2 đã bàn giao, chạy pilot validation ML-1M, merge PR #8 và đăng ký E01. [Evidence](methods/fpgrowth.md) |
| M04 `ease` | EASE v1 đã bàn giao, chạy pilot validation ML-1M, merge PR #10 và đăng ký E01. [Evidence](methods/ease.md) |
| M05 `bpr` | BPR-MF v1 đã đăng ký E01, hoàn thành GPU validation trên shared D03 và merge PR #11. [Evidence](methods/bpr.md) |
| M06 `lightgcn` | LightGCN v1 đã đăng ký E01, hoàn thành GPU validation trên shared D03 và merge PR #11. [Evidence](methods/lightgcn.md) |
| X01 | COMPLETED, PR #12 merged — 12/12 final test run. [Kết quả](x01_final_results.md). |
| X02 | COMPLETED, PR #12 merged — phân tích benchmark, activity cohort, trade-off, research questions và figures. [Phân tích](x02_research_analysis.md). |
| W01-A | APPROVED — [Thiết kế demo Streamlit](10_demo.md). |
| W01-B | COMPLETED, PR #12 merged — 8/8 checkpoint smoke, 3 trang, regression E01/D04. [Evidence](10_demo.md#6-w01-b--implementation-và-evidence). |
| X03 | DEFERRED — MovieLens 20M ngoài phạm vi final release. |
| R01 | Đã merge PR #13 — clean clone D03 khớp X01, X02 replay 75/75 dòng và 4/4 PNG, W01 8/8 checkpoint, 601 regression tests. [Bàn giao kỹ thuật](r01_final_release.md). Báo cáo và slide môn học chưa nằm trong bàn giao kỹ thuật. |

TV1 đã chấp thuận S01–S05 về checkpoint, EDA, data preparation và hướng dẫn dự án. PR #9 đã merge tại `dbff163`, PR #11 tại `9d1756c`, PR #12 tại `7e7b17f`. Tuning thuộc X01, serving thuộc W01. Xem [ghi nhận quyết định](12_decisions.md#s01s04--engineering-simplification).

Kế hoạch lịch sử: Task staging follows approved D03 scope: D03 prepares shared data, D04 implements and tests the proposed interface, D05 follows acceptance and independent review with TV2/TV3 before model integration.
M0: charter, EDA pilot, lock split + APIs. M1: evaluator+POP complete; then parallel models. M2: all models unit+smoke, validation tuning. M3: freeze/test and analysis. M4: demo/report; 20M only if budget available. Suggested 4–6 weeks if team capacity supports; confirm with course deadline. Cross-review TV1->TV3->TV2->TV1; no self-approval.
