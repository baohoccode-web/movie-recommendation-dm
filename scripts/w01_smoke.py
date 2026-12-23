"""Local smoke test with frozen X01 checkpoints; run from the repository root."""

import importlib
import sys
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from movie_rec.contracts import ContractError
from movie_rec.serving.demo import DEMO_RUNS, load_demo_model, load_demo_train

ROOT = Path(__file__).resolve().parents[1]
APP_DIR = ROOT / "apps/streamlit"


def check_app(at):
    assert not at.exception, [error.message for error in at.exception]
    assert not at.error, [error.value for error in at.error]


def main():
    sys.path.insert(0, str(APP_DIR))
    app = importlib.import_module("app")
    train = load_demo_train(app.DATA)
    catalog = set(train.catalog_ids)
    at = AppTest.from_file(str(APP_DIR / "app.py"), default_timeout=60).run()
    check_app(at)
    user = at.selectbox(key="user_widget").value
    seen = set(train.ratings.item_id[train.ratings.user_id == user].tolist())
    movies = app.movie_lookup(train)
    assert len(at.dataframe[0].value) == int((train.ratings.user_id == user).sum())
    for model_id, run in DEMO_RUNS.items():
        prefixes = []
        at.selectbox(key="model_id").set_value(model_id).run()
        for k in (5, 10, 20):
            at.selectbox(key="k_widget").set_value(k).run()
            at.button(key="recommend").click().run()
            check_app(at)
            _, result = at.session_state["recommendation"]
            assert len(result.item_ids) == min(k, len(catalog - seen))
            assert len(result.item_ids) == len(set(result.item_ids))
            assert set(result.item_ids) <= catalog - seen
            assert result.candidate_count == len(catalog - seen)
            table = at.dataframe[-1].value
            assert table["Hạng"].tolist() == list(range(1, len(result.item_ids) + 1))
            assert table["Tên phim"].tolist() == [movies[item][0] for item in result.item_ids]
            assert table["Thể loại"].tolist() == [movies[item][1] for item in result.item_ids]
            prefixes.append(result.item_ids)
        assert prefixes[2][:10] == prefixes[1] and prefixes[1][:5] == prefixes[0]
        print(f"PASS {run.name} seed={run.seed}: K=5/10/20, history/candidates/rank", flush=True)

    # The callable page renderers are the same functions registered by st.navigation.
    compare = AppTest.from_string(
        "from app import render_comparison; render_comparison()", default_timeout=60
    ).run()
    for models in (["pop", "lightgcn"], ["pop", "lightgcn", "ease"]):
        compare.multiselect(key="comparison_models").set_value(models).run()
        compare.button(key="compare").click().run()
        check_app(compare)
        _, results, errors = compare.session_state["comparison"]
        assert len(results) == len(models) and not errors
        sets = [set(result.item_ids) for result in results.values()]
        assert int(compare.metric[3].value) == len(set.union(*sets))
        assert int(compare.metric[4].value) == len(set.intersection(*sets))
        assert int(compare.metric[5].value) == sum(
            sum(item in ids for ids in sets) == 1 for item in set.union(*sets)
        )
        compare.selectbox(key="overlap_filter").set_value("Chung tất cả").run()
        assert len(compare.dataframe[1].value) == len(set.intersection(*sets))
        print(f"PASS Comparison: {len(models)} models, union/intersection/exclusive", flush=True)

    with (
        patch.object(app, "load_demo_train", side_effect=AssertionError("Train cache miss")),
        patch.object(app, "load_demo_model", side_effect=AssertionError("Model cache miss")),
    ):
        warm_users = train.mapping.users.raw_ids[train.activity["user_positive_count"] > 0]
        compare.selectbox(key="user_widget").set_value(int(warm_users[1])).run()
        compare.selectbox(key="k_widget").set_value(20).run()
        compare.button(key="compare").click().run()
        check_app(compare)
        assert len(compare.session_state["comparison"][1]) == 3
    print("PASS TrainBundle and model cache on user/K change", flush=True)

    original_infer = app.infer

    def missing_one(train, model_id, user, k):
        if model_id == "ease":
            raise FileNotFoundError("Missing checkpoint/weights.npy")
        return original_infer(train, model_id, user, k)

    with patch.object(app, "infer", side_effect=missing_one):
        compare.button(key="compare").click().run()
        check_app(compare)
        _, results, errors = compare.session_state["comparison"]
        assert set(results) == {"pop", "lightgcn"} and set(errors) == {"ease"}
        assert compare.warning and "EASE" in compare.warning[0].value
    print("PASS Comparison with one unavailable checkpoint", flush=True)

    benchmark = AppTest.from_string(
        "from benchmark import render_benchmark; render_benchmark()", default_timeout=60
    ).run()
    check_app(benchmark)
    assert len(benchmark.tabs) == 4
    for k in (5, 10, 20):
        benchmark.selectbox(key="benchmark_k").set_value(k).run()
        check_app(benchmark)
        assert len(benchmark.dataframe[0].value) == 8
    assert len(benchmark.get("image")) == 4
    print("PASS Benchmark: 24 X01 rows and 4 X02 images", flush=True)

    # Use a different root to exercise a missing checkpoint without changing real artifacts.
    with TemporaryDirectory() as missing, patch.object(app, "ARTIFACTS", Path(missing)):
        unavailable = AppTest.from_string(
            "from app import render_recommendation; render_recommendation()", default_timeout=60
        ).run()
        unavailable.button(key="recommend").click().run()
        assert not unavailable.exception and unavailable.error
        assert DEMO_RUNS["pop"].run_id in unavailable.error[0].value
        benchmark.run()
        check_app(benchmark)

    bad_train = replace(
        train,
        processed_fingerprint="wrong",
        metadata=replace(train.metadata, processed_fingerprint="wrong"),
    )
    try:
        load_demo_model(bad_train, app.ARTIFACTS, "pop")
    except ContractError:
        pass
    else:
        raise AssertionError("Incompatible fingerprint was accepted.")
    print("PASS Missing checkpoint and incompatible fingerprint", flush=True)


if __name__ == "__main__":
    main()
