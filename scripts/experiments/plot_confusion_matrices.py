"""Generate confusion matrix figures from the experiment metrics."""

from __future__ import annotations

import os
from math import ceil
from pathlib import Path

import pandas as pd

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[2]
METRICS_PATH = PROJECT_ROOT / "outputs/metrics/metrics_summary.csv"
FIGURES_DIR = PROJECT_ROOT / "outputs/figures"
OUTPUT_PATH = FIGURES_DIR / "confusion_matrices.png"

MODEL_LABELS = {
    "logreg_tfidf_mentalrisk_only": "LogReg TF-IDF solo MentalRiskES",
    "logreg_tfidf": "LogReg TF-IDF MentalRiskES + X",
    "logreg_tfidf_x_only": "LogReg TF-IDF solo X",
    "beto_mentalrisk_only": "BETO solo MentalRiskES",
    "beto_mentalrisk_x": "BETO MentalRiskES + X",
    "beto_x_only": "BETO solo X",
}


def plot_matrix(ax: plt.Axes, row: pd.Series) -> None:
    """Plot one 2x2 confusion matrix in thesis-friendly format."""
    matrix = [
        [int(row["tn"]), int(row["fp"])],
        [int(row["fn"]), int(row["tp"])],
    ]
    vmax = max(1, max(max(values) for values in matrix))
    image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=vmax)

    for i, values in enumerate(matrix):
        for j, value in enumerate(values):
            ax.text(
                j,
                i,
                str(value),
                ha="center",
                va="center",
                fontsize=16,
                fontweight="bold",
                color="white" if value >= 25 else "#172033",
            )

    ax.set_xticks([0, 1], labels=["Pred. clase 0", "Pred. clase 1"])
    ax.set_yticks([0, 1], labels=["Real clase 0", "Real clase 1"])
    ax.tick_params(axis="x", rotation=20)
    ax.set_title(MODEL_LABELS.get(str(row["model"]), str(row["model"])), fontsize=12, pad=12)
    ax.set_xlabel(
        f"Precision={row['precision']:.3f} | Recall={row['recall']:.3f} | F1={row['f1']:.3f}",
        fontsize=10,
        labelpad=10,
    )
    return image


def main() -> None:
    if not METRICS_PATH.exists():
        raise FileNotFoundError(f"Metrics file not found: {METRICS_PATH}")

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    metrics = pd.read_csv(METRICS_PATH)
    metrics = metrics[metrics["model"].isin(MODEL_LABELS)].copy()
    metrics = metrics.dropna(subset=["tn", "fp", "fn", "tp"])
    if metrics.empty:
        raise ValueError("No evaluated model rows found in metrics_summary.csv")

    ncols = min(3, len(metrics))
    nrows = ceil(len(metrics) / ncols)
    fig, axes_grid = plt.subplots(
        nrows,
        ncols,
        figsize=(5.2 * ncols, 4.6 * nrows),
        constrained_layout=True,
        squeeze=False,
    )
    axes = axes_grid.ravel().tolist()

    last_image = None
    for ax, (_, row) in zip(axes, metrics.iterrows(), strict=False):
        last_image = plot_matrix(ax, row)
    for ax in axes[len(metrics) :]:
        ax.axis("off")

    fig.suptitle("Matrices de confusion por modelo evaluado", fontsize=16, fontweight="bold")
    if last_image is not None:
        fig.colorbar(last_image, ax=axes[: len(metrics)], shrink=0.82, label="Cantidad de textos")
    fig.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
