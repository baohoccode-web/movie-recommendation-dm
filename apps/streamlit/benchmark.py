"""Render the published aggregate X01 results and the existing X02 figures."""

from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
FIGURES = (
    (
        "Ranking quality",
        "01_ranking.png",
        "LightGCN dẫn NDCG@10 (0,243641). EASE dẫn NDCG@5, NDCG@20 và Recall@10/@20.",
    ),
    (
        "Coverage & novelty",
        "02_tradeoff.png",
        (
            "BPR-MF có coverage@10 17,79% trong nhóm vượt POP về NDCG@10. "
            "Content có coverage và novelty cao, relevance thấp."
        ),
    ),
    (
        "User activity",
        "03_activity.png",
        "LightGCN dẫn nhóm 1–20 positive train (n=125), EASE dẫn nhóm >100 (n=459).",
    ),
    (
        "Neural analysis",
        "04_neural.png",
        (
            "Độ sâu L=1/2/3 trên validation, seed 42. Final test sử dụng cả ba seed. "
            "LightGCN có NDCG@10 cao hơn BPR-MF ở cả ba seed."
        ),
    ),
)


def read_x01_table(path: Path) -> pd.DataFrame:
    report = path.read_text(encoding="utf-8")
    section = report.split("## 2. ", 1)[1].split("## 3. ", 1)[0]
    rows = [
        line.strip().strip("|").split("|") for line in section.splitlines() if line.startswith("|")
    ]
    header = [value.strip() for value in rows[0]]
    table = pd.DataFrame([[value.strip() for value in row] for row in rows[2:]], columns=header)
    table["K"] = table["K"].astype(int)
    if len(table) != 24 or any(table[table.K == k]["Model"].nunique() != 8 for k in (5, 10, 20)):
        raise ValueError("Bảng X01 không đủ tám model tại ba giá trị K.")
    return table


def render_benchmark() -> None:
    st.title("Benchmark & Analysis")
    st.caption("Kết quả nghiên cứu X01-D đã công bố trong repository · Phân tích X02")
    first, second, third = st.columns(3)
    first.metric("Final test cohort", "990 user")
    second.metric("Model / run", "8 / 12")
    third.metric("Primary metric", "NDCG@10")
    st.info("MovieLens 1M · warm_topk_v1 · Global temporal 80/10/10 · Positive ≥4 · Full ranking")
    st.subheader("Kết quả chính thức")
    k = st.selectbox("Top-K benchmark", [5, 10, 20], index=1, key="benchmark_k")
    try:
        table = read_x01_table(ROOT / "docs/x01_final_results.md")
        st.dataframe(table[table.K == k].drop(columns="K"), hide_index=True, width="stretch")
    except (OSError, ValueError, IndexError, KeyError) as exc:
        st.error(f"Không đọc được bảng X01: {exc}")
    st.caption(
        "Nguồn: docs/x01_final_results.md §2. Precision, Recall, NDCG macro; novelty (bit); "
        "coverage (0–1) trước/sau fallback. Neural: mean ± sample SD, seed 42/123/2026."
    )
    st.subheader("Phân tích nghiên cứu")
    for tab, (_, filename, caption) in zip(st.tabs([figure[0] for figure in FIGURES]), FIGURES):
        with tab:
            image = ROOT / "reports/figures/x02_ml1m" / filename
            if image.is_file():
                st.image(str(image), width="stretch")
                st.write(caption)
            else:
                st.warning(f"Thiếu biểu đồ X02: {filename}")
    st.caption("Nguồn: docs/x02_research_analysis.md và reports/figures/x02_ml1m/.")
    st.warning(
        "Kết quả mô tả warm cohort. Chưa kiểm định ý nghĩa thống kê, cold-start "
        "hay hiệu quả item-level head/tail."
    )
