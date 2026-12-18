# Decision log
| ID | Status | Decision | Rationale |
|---|---|---|---|
| D001 | agreed | 1M primary; 20M independent stretch | stable benchmark + local |
| D002 | agreed | Most Popular + ItemCF, Content, FP-Growth, BPR-MF, EASE, LightGCN | 6 methods + baseline |
| D003 | agreed | 3 members, local-first, AI-assisted not prompt-only | constraints |
| D004 | proposed | Top-K and positive>=4 | alignment with ranking; confirm EDA |
| D005 | proposed | global temporal 80/10/10, full ranking, warm primary | avoid future leakage; confirm cohort |
| D006 | proposed | Streamlit demo, Python 3.12/uv | local integration |
| D007 | proposed | roles TV1/2/3 + PM; 12 trials cap; seeds | review workloads |
| D008 | proposed | common fallback pop, log raw coverage | fair no-score handling |
| D009 | proposed | main guarded by PR review; no raw data/reuse slides | collaboration |
New entries: date, author, old/new choice, evidence, impact, approving reviewers. If protocol changes after viewing test, declare new exploratory version (never overwrite previous run).
