# Evaluation protocol — DRAFT đến khi EDA lock
Primary: warm-start Top-K full ranking, K=5,10,20, NDCG@10 primary; positives rating>=4. Global chronological splits như data pipeline. Tập user chung cho tất cả models: train positive history >=1 và ít nhất 1 relevant eligible item ở partition. Report exclusions/counts/cold. Candidates = train eligible catalog minus all earlier observed (including low ratings). Relevant = positives intersect candidates. Test cutoff: filter cả val seen; model và transforms train-only (không val refit trong primary). Không dùng test để chọn threshold, model, grid.
## Metrics
- Precision@K = hit/K (kể cả output thiếu K); Recall@K = hit/|relevant|; NDCG@K với binary relevance và ideal min(K,|relevant|); user macro average. Empty relevance excluded theo common rule và count.
- Coverage = distinct recommended eligible items / eligible catalog size; novelty = mean -log2(smoothed train item popularity probability) với smoothing ghi rõ; fallback rate/no-rule rate.
- wall time train & inference, peak RAM/VRAM nếu đo; hardware, batch size, package versions.
- Theo cohort: train-positive count, item popular/long-tail từ train. Cold user/item là separate protocol; không tính điểm chung warm.
## Fair comparison
Shared candidate and tie-break. Missing/NaN scores -> fail hoặc explicitly missing; không dùng future info. Baseline fallback policy chung cho missing recommendations, báo cáo raw coverage trước fallback. Tuning cùng ngân sách đề xuất tối đa 12 trials/model, deterministic models 1 run; stochastic top config seeds 42, 123, 2026 (val first, run test only once per frozen seed). Chọn dựa val NDCG@10; test scores được report sau lock. Không so raw numbers từ papers nếu split khác.
## Experiments
E0 dataset audit; E1 baseline+6; E2 ItemCF variants/rule threshold; E3 BPR vs LightGCN depth; E4 cohort/fallback; E5 20M 2–3 model sau E1; CI bootstrap across users optional. Không giả định sampled ranking giống full ranking.
