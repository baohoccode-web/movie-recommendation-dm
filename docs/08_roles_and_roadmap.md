# Roles, ownership & roadmap
Chưa biết tên/thời hạn thật; TV1/TV2/TV3 là placeholders. PM là vai trò kiêm nhiệm (đề xuất bạn), chưa gán vào TV nào. Không lấy số model làm thước đo workload.
| Vai trò | Chính | Phụ / review | Sản phẩm |
|---|---|---|---|
| TV1 Data & similarity | data ingestion, EDA, common split, Most Popular, ItemCF, Content, UserCF | review UI data/inference; clustering analysis | manifest + 4 adapters + data tests |
| TV2 Patterns & evaluation | FP-Growth, EASE, candidate builder/evaluator, score aggregation | review TV1 split; report plots | 2 adapters + evaluator + benchmark report |
| TV3 Latent & graph | BPR-MF, LightGCN, GPU/CPU runs, checkpoint loading convention | review numerical tests/graph; inference service | 2 adapters + ablation + serving |
| PM (kiêm) | priority, scope, decision log, PR merge/release | ensure independent review, prevent leakage | frozen protocol and final integration |
| Cả nhóm | paper notes, tests, report/demo | cross-review | reproducible deliverables |

## Task backlog (IDs; chưa tạo GitHub issues)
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
| M07 UserCF | TV1 | D04 (fit/score), E01 (benchmark integration) | M07-A.2 scope/design reconciliation, M07-B adapter/tests, M07-C independent audit, M07-D performance/checkpoint/integration, M07-E release handover |
| X01 tune+lock config+run test | all | M01–M07, E01 | shared frozen protocol/results for eight models |
| X02 cohort/error analysis | TV2+all | X01 | charts + limitations |
| W01 Streamlit demo | TV1 UI, TV3 serving, TV2 charts | E01 first, X01 final | no fake outputs/missing artifact graceful |
| X03 20M extension | all | X01 | choose 2–3 with RAM pilot; retrain |
| R01 final report/reproduce/release | PM+all | X01,X02,W01 | one clean clone reproduction, evidence |

## Milestones (relative, không giả định deadline)

D014 (TV1, M07-A.2) bổ sung M07 UserCF vào scope tám model. M03 FP-Growth vẫn thuộc TV2, M02 bao gồm ItemCF và Content, các task M01–M06 giữ nguyên phân công. POP, ItemCF và UserCF đã triển khai; UserCF chờ TV1 merge review. Content, FP-Growth, EASE, BPR-MF và LightGCN còn trong kế hoạch. M07-B/C/D đã kiểm chứng độc lập trên D04. Tích hợp benchmark phụ thuộc E01 được chấp nhận trước X01. Bằng chứng nghiên cứu M03-A và audit M03-A.1 được tiếp nhận làm provenance cho [thiết kế M07](methods/usercf.md).

Task staging follows approved D03 scope: D03 prepares shared data, D04 implements and tests the proposed interface, D05 follows acceptance and independent review with TV2/TV3 before model integration.
M0: charter, EDA pilot, lock split + APIs. M1: evaluator+POP complete; then parallel models. M2: all models unit+smoke, validation tuning. M3: freeze/test and analysis. M4: demo/report; 20M only if budget available. Suggested 4–6 weeks if team capacity supports; confirm with course deadline. Cross-review TV1->TV3->TV2->TV1; no self-approval.
