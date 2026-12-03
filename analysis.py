"""Reproduce the exploratory analysis of the supplied enforcement sample."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import ttest_ind
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
LOG_FINE = "log10_fine"


def load_sample(path):
    raw = pd.read_csv(path)
    years = pd.to_numeric(raw["Year"], errors="coerce")
    amounts = pd.to_numeric(raw["Fine_Amount"], errors="coerce")
    valid = (
        raw["Currency"].eq("EUR")
        & np.isfinite(years)
        & years.mod(1).eq(0)
        & np.isfinite(amounts)
        & amounts.gt(0)
    )
    sample = raw.loc[valid].assign(
        Year=years[valid].astype(int), Fine_Amount=amounts[valid],
        log10_fine=np.log10(amounts[valid]),
    )
    return raw, sample


def save_charts(sample, yearly, fitted, coordinates, out):
    plt.style.use("seaborn-v0_8-whitegrid")
    year, log_fine = sample["Year"], sample[LOG_FINE]
    fine_label = "Log10 fine (EUR)"

    def save(fig, ax, name, title, xlabel, ylabel):
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
        fig.tight_layout()
        fig.savefig(out / f"{name}.png", dpi=160)
        plt.close(fig)

    fig, ax = plt.subplots()
    ax.hist(log_fine, bins=10)
    save(fig, ax, "01_distribution", "Distribution of recorded fines", fine_label, "Records")

    fig, ax = plt.subplots()
    ax.bar(yearly.index, yearly["total_eur"] / 1e6)
    save(fig, ax, "02_yearly_totals", "Recorded fines by year", "Recorded year", "Total (EUR millions)")

    fig, ax = plt.subplots()
    ax.boxplot(log_fine)
    ax.set_xticks([])
    save(fig, ax, "03_boxplot", "Spread of recorded fines", "", fine_label)

    fig, ax = plt.subplots()
    corr = sample[["Year", "Fine_Amount", LOG_FINE]].corr()
    labels = ["Year", "Fine (EUR)", "Log fine"]
    heatmap = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(3), labels)
    ax.set_yticks(range(3), labels)
    fig.colorbar(heatmap, ax=ax)
    save(fig, ax, "04_correlation", "Pearson correlations", "", "")

    fig, ax = plt.subplots()
    ax.scatter(year, log_fine, alpha=0.75)
    save(fig, ax, "05_year_scatter", "Recorded fine amounts by year", "Recorded year", fine_label)

    fig, ax = plt.subplots()
    ax.scatter(year, log_fine, alpha=0.65)
    ax.plot(fitted["Year"], fitted["prediction"], color="#be4a31")
    save(fig, ax, "06_regression", "Year-only linear regression (full sample)", "Recorded year", fine_label)

    for name, title, x, y, xlabel, ylabel in [
        ("07_clusters", "K-means groups", year, log_fine, "Recorded year", fine_label),
        ("08_pca", "K-means groups in PCA coordinates", coordinates[:, 0], coordinates[:, 1], "PC 1", "PC 2"),
    ]:
        fig, ax = plt.subplots()
        for cluster in sorted(sample["cluster"].unique()):
            mask = sample["cluster"].eq(cluster)
            ax.scatter(x[mask], y[mask], label=f"Cluster {cluster}")
        ax.legend()
        save(fig, ax, name, title, xlabel, ylabel)


def run(path, out):
    raw, sample = load_sample(path)
    year, y = sample["Year"], sample[LOG_FINE]
    x = sample[["Year"]]
    train = year.le(2023)
    early, late = y[year.le(2022)], y[year.ge(2023)]
    if min(len(early), len(late), train.sum(), (~train).sum()) < 2:
        raise ValueError("Each test period and each regression split needs at least two records.")
    features = sample[["Year", LOG_FINE]]
    if features.std().eq(0).any() or len(features.drop_duplicates()) < 3:
        raise ValueError("Clustering requires variable features and at least three distinct observations.")

    model = LinearRegression().fit(x, y)
    temporal_model = LinearRegression().fit(x[train], y[train])
    fitted = x.drop_duplicates().sort_values("Year").assign(
        prediction=lambda grid: model.predict(grid)
    )
    welch = ttest_ind(early, late, equal_var=False)
    interval = welch.confidence_interval()
    standardized = (features - features.mean()) / features.std()
    sample["cluster"] = KMeans(n_clusters=3, random_state=0, n_init=10).fit_predict(standardized)
    pca = PCA(n_components=2)
    coordinates = pca.fit_transform(standardized)
    yearly = sample.groupby("Year")["Fine_Amount"].agg(
        records="size", total_eur="sum", median_eur="median"
    )
    clusters = sample.groupby("cluster").agg(
        records=("Year", "size"), first_year=("Year", "min"),
        last_year=("Year", "max"), mean_year=("Year", "mean"),
        median_fine_eur=("Fine_Amount", "median"),
    )
    metrics = {
        "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "input_records": len(raw),
        "analyzed_records": len(sample),
        "exact_duplicate_input_rows": int(raw.duplicated().sum()),
        "year_min": int(year.min()),
        "year_max": int(year.max()),
        "total_eur": float(sample["Fine_Amount"].sum()),
        "median_eur": float(sample["Fine_Amount"].median()),
        "regression": {
            "full_sample_r2": model.score(x, y),
            "slope_log10_eur_per_year": float(model.coef_[0]),
            "intercept": float(model.intercept_),
            "train_n": int(train.sum()),
            "test_n": int((~train).sum()),
            "train_r2": temporal_model.score(x[train], y[train]),
            "test_r2": temporal_model.score(x[~train], y[~train]),
        },
        "welch_two_sided": {
            "early_n": len(early), "late_n": len(late),
            "early_mean_log10": float(early.mean()), "late_mean_log10": float(late.mean()),
            "t": float(welch.statistic), "df": float(welch.df), "p": float(welch.pvalue),
            "ci95_early_minus_late_log10": [float(interval.low), float(interval.high)],
        },
        "pca_explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
    }

    out.mkdir(parents=True, exist_ok=True)
    yearly.to_csv(out / "yearly_summary.csv")
    clusters.to_csv(out / "cluster_summary.csv")
    sample.assign(pc1=coordinates[:, 0], pc2=coordinates[:, 1]).to_csv(
        out / "analyzed_records.csv", index=False
    )
    summary = json.dumps(metrics, indent=2, allow_nan=False)
    (out / "metrics.json").write_text(summary + "\n", encoding="utf-8")
    save_charts(sample, yearly, fitted, coordinates, out)
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/gdpr_fines_dataset.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()
    run(args.data, args.output)
