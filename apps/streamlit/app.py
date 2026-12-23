"""Local MovieLens demo using only train histories and selected X01 checkpoints."""

from pathlib import Path

import pandas as pd
import streamlit as st
from benchmark import render_benchmark

from movie_rec.data.prepared_io import read_manifest
from movie_rec.serving.demo import DEMO_RUNS, load_demo_model, load_demo_train, recommend_from_train

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/processed/ml1m/warm_topk_v1"
ARTIFACTS = ROOT / "artifacts"
NAMES = {key: run.name for key, run in DEMO_RUNS.items()}
KS = [5, 10, 20]


@st.cache_resource
def cached_train(directory: Path, fingerprint: str):
    return load_demo_train(directory)


@st.cache_resource
def cached_model(
    directory: Path,
    fingerprint: str,
    artifact_root: Path,
    model_id: str,
    run_id: str,
    manifest_sha256: str,
    _train,
):
    return load_demo_model(_train, artifact_root, model_id)


def inference_controls():
    try:
        fingerprint = read_manifest(DATA)["processed_fingerprint"]
        train = cached_train(DATA, fingerprint)
    except (OSError, ValueError, KeyError) as exc:
        st.error(f"Không thể mở TrainBundle X01 tại {DATA}: {exc}")
        st.info("Kiểm tra bundle local theo D04. Trang Benchmark & Analysis vẫn sử dụng được.")
        st.stop()
    users = train.mapping.users.raw_ids[train.activity["user_positive_count"] > 0].tolist()
    if not users:
        st.error("Không có user có positive train rating trong bundle.")
        st.stop()
    st.sidebar.divider()
    st.sidebar.subheader("Thiết lập gợi ý")
    user = st.sidebar.selectbox(
        "MovieLens user ID",
        users,
        key="user_widget",
        index=users.index(st.session_state.get("selected_user", users[0])),
    )
    k = st.sidebar.selectbox(
        "Top-K", KS, key="k_widget", index=KS.index(st.session_state.get("selected_k", 10))
    )
    st.session_state.selected_user = user
    st.session_state.selected_k = k
    st.sidebar.caption("Gợi ý từ lịch sử train · warm user · CPU inference")
    return train, user, k


def movie_lookup(train):
    return {
        movie["item_id"]: (movie["title"], ", ".join(movie["genres"])) for movie in train.movies
    }


def show_history(train, user, movies):
    index = int(train.mapping.users.encode(user))
    mask = train.ratings.user_index == index
    ids = train.ratings.item_id[mask].tolist()
    history = pd.DataFrame(
        {
            "Tên phim": [movies[item][0] for item in ids],
            "Thể loại": [movies[item][1] for item in ids],
            "Rating": train.ratings.rating[mask],
            "Thời điểm (UTC)": pd.to_datetime(train.ratings.timestamp[mask], unit="s", utc=True),
        }
    ).sort_values("Thời điểm (UTC)", ascending=False)
    first, second, third = st.columns(3)
    first.metric("MovieLens user", str(user))
    second.metric("Rating trong train", len(history))
    third.metric("Positive rating (≥4)", int(train.activity["user_positive_count"][index]))
    with st.expander("Lịch sử rating trong train", expanded=True):
        st.dataframe(history, hide_index=True, width="stretch", height=240)


def infer(train, model_id, user, k):
    run = DEMO_RUNS[model_id]
    model = cached_model(
        DATA,
        train.processed_fingerprint,
        ARTIFACTS,
        model_id,
        run.run_id,
        run.manifest_sha256,
        train,
    )
    return recommend_from_train(train, model, user, k)


def run_caption(model_id):
    run = DEMO_RUNS[model_id]
    seed = f" · seed {run.seed}" if run.seed is not None else ""
    return f"{run.name} · X01 checkpoint {run.run_id}{seed}"


def recommendation_table(result, movies):
    return pd.DataFrame(
        [
            {
                "Hạng": rank,
                "Tên phim": movies[item][0],
                "Thể loại": movies[item][1],
                "Nguồn": "Popularity fallback" if item in result.fallback_items else "Model",
            }
            for rank, item in enumerate(result.item_ids, 1)
        ],
        columns=["Hạng", "Tên phim", "Thể loại", "Nguồn"],
    )


def comparison_table(results, movies):
    ranks = {
        key: {item: rank for rank, item in enumerate(result.item_ids, 1)}
        for key, result in results.items()
    }
    items = set().union(*(rank.keys() for rank in ranks.values()))
    rows = []
    for item in sorted(items):
        row = {
            "Tên phim": movies[item][0],
            "Thể loại": movies[item][1],
            "Số model": sum(item in rank for rank in ranks.values()),
        }
        for key, rank in ranks.items():
            row[NAMES[key]] = (
                f"{rank[item]}{'*' if item in results[key].fallback_items else ''}"
                if item in rank
                else ""
            )
        rows.append(row)
    columns = ["Tên phim", "Thể loại", "Số model", *(NAMES[key] for key in results)]
    return pd.DataFrame(rows, columns=columns).sort_values(
        "Số model", ascending=False, kind="stable"
    )


def render_recommendation():
    st.title("Movie Recommendation")
    st.caption("Gợi ý từ lịch sử train · Danh sách phim chưa được user rating trong train")
    train, user, k = inference_controls()
    movies = movie_lookup(train)
    show_history(train, user, movies)
    left, right = st.columns([3, 1], vertical_alignment="bottom")
    model_id = left.selectbox("Model", list(NAMES), format_func=NAMES.get, key="model_id")
    signature = (user, k, model_id)
    if right.button("Gợi ý", type="primary", width="stretch", key="recommend"):
        st.session_state.pop("recommendation", None)
        with st.spinner("Đang load checkpoint và xếp hạng phim..."):
            try:
                result = infer(train, model_id, user, k)
                st.session_state.recommendation = (signature, result)
            except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
                st.error(f"{run_caption(model_id)} — Không thể gợi ý: {exc}")
    saved = st.session_state.get("recommendation")
    if saved and saved[0] == signature:
        result = saved[1]
        st.subheader(f"Top-{k} gợi ý")
        st.caption(run_caption(model_id))
        st.dataframe(recommendation_table(result, movies), hide_index=True, width="stretch")
        st.caption(
            f"{len(result.item_ids)}/{k} phim · {result.candidate_count} candidate · "
            f"{result.fallback_count} fallback"
        )


def render_comparison():
    st.title("Model Comparison")
    st.caption("Gợi ý từ lịch sử train · Cùng user, Top-K và candidate pool")
    train, user, k = inference_controls()
    movies = movie_lookup(train)
    show_history(train, user, movies)
    model_ids = st.multiselect(
        "Chọn model",
        list(NAMES),
        default=["pop", "lightgcn"],
        format_func=NAMES.get,
        key="comparison_models",
    )
    signature = (user, k, tuple(model_ids))
    if st.button("So sánh", type="primary", disabled=len(model_ids) < 2, key="compare"):
        results, errors = {}, {}
        with st.spinner("Đang tạo danh sách Top-K từ các checkpoint..."):
            for model_id in model_ids:
                try:
                    results[model_id] = infer(train, model_id, user, k)
                except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
                    errors[model_id] = str(exc)
        st.session_state.comparison = (signature, results, errors)
    if len(model_ids) < 2:
        st.info("Chọn ít nhất hai model để so sánh.")
    saved = st.session_state.get("comparison")
    if not saved or saved[0] != signature:
        return
    _, results, errors = saved
    for model_id, error in errors.items():
        st.warning(f"{run_caption(model_id)} — Không thể gợi ý: {error}")
    if len(results) < 2:
        st.info("Cần ít nhất hai model load và score thành công để so sánh.")
        return
    st.subheader(f"So sánh Top-{k} · {len(results)} model")
    table = comparison_table(results, movies)
    first, second, third = st.columns(3)
    first.metric("Tổng phim khác nhau", len(table))
    second.metric("Chung tất cả", int((table["Số model"] == len(results)).sum()))
    third.metric("Riêng một model", int((table["Số model"] == 1).sum()))
    filters = ["Tất cả", "Chung tất cả", "Chung một số", *(f"Riêng {NAMES[m]}" for m in results)]
    selection = st.selectbox("Lọc phim", filters, key="overlap_filter")
    if selection == "Chung tất cả":
        table = table[table["Số model"] == len(results)]
    elif selection == "Chung một số":
        table = table[(table["Số model"] > 1) & (table["Số model"] < len(results))]
    elif selection.startswith("Riêng "):
        table = table[(table["Số model"] == 1) & (table[selection[6:]] != "")]
    st.dataframe(table, hide_index=True, width="stretch")
    st.caption("Các cột model biểu thị thứ hạng. Ô trống: phim vắng mặt. *: Popularity fallback.")
    with st.expander("Checkpoint và danh sách từng model"):
        for model_id, result in results.items():
            st.markdown(f"**{run_caption(model_id)}**")
            st.dataframe(recommendation_table(result, movies), hide_index=True, width="stretch")


def main():
    st.set_page_config(page_title="MovieLens · Data Mining", layout="wide")
    st.sidebar.title("MovieLens 1M")
    st.sidebar.caption("Personalized Movie Recommendation")
    page = st.navigation(
        [
            st.Page(render_recommendation, title="Movie Recommendation", default=True),
            st.Page(render_comparison, title="Model Comparison"),
            st.Page(render_benchmark, title="Benchmark & Analysis"),
        ]
    )
    page.run()


if __name__ == "__main__":
    main()
