"""D02 research figures from in-memory data and aggregate statistics."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from movie_rec.data.eda import entity_counts

BLUE = "#286398"
TEAL = "#168475"
ORANGE = "#d38128"
FIGURES = (
    "01_rating_distribution.png",
    "02_activity_popularity.png",
    "03_long_tail_cumulative.png",
    "04_genres.png",
    "05_interactions_over_time.png",
    "06_release_year.png",
    "07_popularity_vs_average_rating.png",
    "08_positive_thresholds.png",
    "09_sparsity_blocks.png",
    "10_temporal_feasibility.png",
)


def _save(fig, destination: Path) -> None:
    fig.savefig(destination, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _log_hist(ax, counts: pd.Series, color: str, xlabel: str, ylabel: str) -> None:
    positive = counts[counts > 0]
    if len(positive):
        bins = np.geomspace(1, max(2, int(positive.max()) + 1), 29)
        ax.hist(positive, bins=bins, color=color, edgecolor="white")
        ax.set_xscale("log")
        ax.set_yscale("log")
    ax.set(xlabel=xlabel, ylabel=ylabel)


def _percent(value: float | None) -> float:
    return 100 * value if value is not None else 0.0


def render_figures(
    ratings: pd.DataFrame,
    movies: pd.DataFrame,
    users: pd.Index,
    summary: dict,
    output: Path,
) -> list[str]:
    """Save ten figure files. Every plotted point is measured or an aggregate of source data."""
    plt.switch_backend("Agg")
    output.mkdir(parents=True, exist_ok=True)
    full = summary["descriptive_full"]
    user_counts, movie_counts = entity_counts(ratings, users, movies)
    user_mean = ratings.groupby("user_id")["rating"].mean()
    item_stats = ratings.groupby("item_id")["rating"].agg(["size", "mean"])
    with plt.rc_context(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.18,
            "axes.axisbelow": True,
        }
    ):
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
        stars = np.arange(1, 6)
        counts = [full["ratings"]["counts"][str(s)] for s in stars]
        bars = axes[0].bar(stars, counts, color=BLUE)
        axes[0].bar_label(bars, labels=[f"{n / 1000:.0f}k" for n in counts], padding=2)
        axes[0].set(title="All ratings", xlabel="Stars", ylabel="Ratings", xticks=stars)
        axes[1].hist(user_mean, bins=np.linspace(1, 5, 25), color=TEAL)
        axes[1].set(title="Mean rating per user", xlabel="Mean stars", ylabel="Users")
        axes[2].hist(item_stats["mean"], bins=np.linspace(1, 5, 25), color=ORANGE)
        axes[2].set(title="Mean rating per rated movie", xlabel="Mean stars", ylabel="Movies")
        fig.suptitle("MovieLens 1M | Explicit rating distribution")
        _save(fig, output / FIGURES[0])

        fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        _log_hist(axes[0], user_counts, BLUE, "Ratings per user (log)", "Users (log)")
        _log_hist(axes[1], movie_counts, TEAL, "Ratings per movie (log)", "Movies (log)")
        axes[0].set_title("User activity")
        axes[1].set_title(
            f"Rated movie popularity | {(movie_counts == 0).sum()} unrated catalog movies"
        )
        fig.suptitle("Full dataset | Log-binned activity distributions")
        _save(fig, output / FIGURES[1])

        descending = np.sort(movie_counts.to_numpy())[::-1]
        ranks = np.arange(1, len(descending) + 1)
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        positive = descending > 0
        axes[0].plot(ranks[positive], descending[positive], color=BLUE)
        if positive.any():
            axes[0].set(xscale="log", yscale="log")
        axes[0].set(
            title="Rated movie rank-frequency",
            xlabel="Popularity rank (log)",
            ylabel="Ratings (log)",
        )
        if descending.sum():
            axes[1].plot(
                100 * ranks / len(ranks), 100 * np.cumsum(descending) / descending.sum(), color=TEAL
            )
        axes[1].plot([0, 100], [0, 100], linestyle="--", color="gray", label="Uniform")
        axes[1].set(
            title="Cumulative share (all catalog movies)",
            xlabel="Top catalog movies (%)",
            ylabel="Cumulative ratings (%)",
            xlim=(0, 100),
            ylim=(0, 102),
        )
        axes[1].legend()
        fig.suptitle("Full dataset | Popularity concentration and long tail")
        _save(fig, output / FIGURES[2])

        metadata = full["metadata"]
        genres = metadata["genre_labels"]
        genre_counts = pd.Series(metadata["catalog_genre_counts"]).sort_values()
        fig, axes = plt.subplots(
            1, 2, figsize=(13, 7), layout="constrained", width_ratios=[1, 1.45]
        )
        axes[0].barh(genre_counts.index, genre_counts, color=BLUE)
        axes[0].set(title="Catalog movies per genre", xlabel="Movies (multi-label)")
        heatmap = axes[1].imshow(metadata["genre_cooccurrence_catalog"], cmap="Blues")
        axes[1].set_xticks(range(len(genres)), genres, rotation=55, ha="right")
        axes[1].set_yticks(range(len(genres)), genres)
        axes[1].set(title="Genre co-occurrence", xlabel="Genre", ylabel="Genre")
        axes[1].grid(False)
        fig.colorbar(heatmap, ax=axes[1], label="Movies sharing both genres", shrink=0.75)
        fig.suptitle("Full catalog | Content metadata coverage")
        _save(fig, output / FIGURES[3])

        months = pd.DataFrame(full["temporal"]["monthly"])
        fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True, layout="constrained")
        if len(months):
            month_dates = pd.to_datetime(months["month"], format="%Y-%m")
            axes[0].plot(month_dates, months["interactions"], color=BLUE)
            axes[1].plot(month_dates, months["active_users"], label="Users", color=TEAL)
            axes[1].plot(month_dates, months["active_items"], label="Movies", color=ORANGE)
            axes[2].plot(month_dates, months["mean_rating"], color=BLUE)
            axes[1].legend()
        axes[0].set(ylabel="Ratings per month")
        axes[1].set(ylabel="Unique entities")
        axes[2].set(ylabel="Mean stars", xlabel="Rating month (UTC)", ylim=(1, 5))
        fig.suptitle("Full dataset | Rating activity over time")
        _save(fig, output / FIGURES[4])

        years = metadata["release_year_counts"]
        fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
        ax.bar([int(year) for year in years], list(years.values()), color=TEAL)
        ax.set(
            title="Full catalog | Release year from title", xlabel="Release year", ylabel="Movies"
        )
        _save(fig, output / FIGURES[5])

        fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
        if len(item_stats):
            points = ax.hexbin(
                item_stats["size"],
                item_stats["mean"],
                xscale="log",
                gridsize=30,
                mincnt=1,
                cmap="viridis",
                bins="log",
            )
            fig.colorbar(points, ax=ax, label="Movies per bin (log color scale)")
        ax.set(
            title="Rated movies | Popularity versus average rating",
            xlabel="Ratings per movie (log)",
            ylabel="Mean stars",
            ylim=(0.9, 5.1),
        )
        _save(fig, output / FIGURES[6])

        fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
        positions = np.arange(3)
        for shift, label, profile, color in (
            (-0.18, "All data / full catalog", full["thresholds"], BLUE),
            (0.18, "Draft train / train catalog", summary["development_train"]["thresholds"], TEAL),
        ):
            axes[0].bar(
                positions + shift,
                [v["positive_pairs"] for v in profile],
                width=0.34,
                label=label,
                color=color,
            )
            axes[1].bar(
                positions + shift,
                [_percent(v["density"]) for v in profile],
                width=0.34,
                color=color,
            )
            axes[2].bar(
                positions + shift,
                [_percent(v["item_coverage"]) for v in profile],
                width=0.34,
                color=color,
            )
        for ax, ylabel in zip(
            axes, ("Positive pairs", "Matrix density (%)", "Item coverage (%)"), strict=True
        ):
            ax.set(
                xticks=positions,
                xticklabels=["3+", "4+", "5+"],
                xlabel="Rating threshold",
                ylabel=ylabel,
            )
        axes[0].legend(fontsize=8)
        fig.suptitle("Rate-threshold sensitivity | Descriptive vs training window")
        _save(fig, output / FIGURES[7])

        sample = summary["sparsity_sample"]
        fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
        matrix = np.asarray(sample["block_density"])
        if matrix.size:
            plot = ax.imshow(100 * matrix, cmap="Blues", vmin=0, aspect="auto")
            fig.colorbar(plot, ax=ax, label="Observed cells (%)")
        ax.set(
            title=f"Sample: {sample['sample_users']} users × {sample['sample_items']} catalog movies (seed 42)",
            xlabel="Random movie groups (up to 20 per block)",
            ylabel="Random user groups (up to 20 per block)",
        )
        ax.grid(False)
        _save(fig, output / FIGURES[8])

        feasibility = summary["temporal_feasibility"]
        compared = feasibility["development_comparison"]
        parts = [
            compared["global"]["validation"],
            compared["per_user"]["validation"],
            feasibility["fixed_test_feasibility_audit_only"],
        ]
        labels = ["Global\ndev validation", "Per-user\ndev validation", "Fixed global\ntest audit"]
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        axes[0].bar(
            positions - 0.18,
            [_percent(p["cold_user_fraction"]) for p in parts],
            0.34,
            label="Users",
            color=BLUE,
        )
        axes[0].bar(
            positions + 0.18,
            [_percent(p["cold_item_fraction"]) for p in parts],
            0.34,
            label="Movies",
            color=ORANGE,
        )
        axes[0].set(
            ylabel="Cold vs train (% of distinct entities)", xticks=positions, xticklabels=labels
        )
        axes[0].legend()
        axes[1].bar(
            positions, [p["users"] for p in parts], label="Partition users", color="#c5d7e8"
        )
        axes[1].bar(
            positions,
            [p["warm_eligible_users"] for p in parts],
            label="Warm with relevant items",
            color=TEAL,
        )
        axes[1].set(ylabel="Distinct users", xticks=positions, xticklabels=labels)
        axes[1].legend(fontsize=8)
        fig.suptitle("Draft temporal feasibility | Test is audit only")
        _save(fig, output / FIGURES[9])
    return list(FIGURES)
