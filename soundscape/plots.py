"""Figures. Every function returns a matplotlib Figure; the caller saves it.

Colour roles (light surface):
- clusters are categorical, assigned in a fixed order and never cycled;
- spectrograms are sequential, one blue hue from light to dark;
- standardised MFCC means are centred on zero, so they use a diverging
  blue-grey-red map, not a rainbow.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
import librosa.display  # noqa: E402
import seaborn as sns  # noqa: E402
from scipy.cluster.hierarchy import dendrogram  # noqa: E402

CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "blue_seq",
    ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"],
)
DIVERGING = LinearSegmentedColormap.from_list("blue_grey_red", ["#0e3d7e", "#257de0", "#efefef", "#ec4647", "#7a1516"])
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
MARKERS = ["o", "^", "s", "D", "v", "P", "X", "*"]  # shape doubles the colour so clusters never rely on hue alone


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": AXIS,
            "axes.labelcolor": INK_2,
            "axes.titlecolor": INK,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "legend.frameon": False,
            "figure.dpi": 120,
        }
    )


def cluster_color(k: int) -> str:
    return CATEGORICAL[k % len(CATEGORICAL)]


def plot_spectrogram(S_db: np.ndarray, sr: int, hop_length: int, title: str):
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.grid(False)
    img = librosa.display.specshow(
        S_db, sr=sr, hop_length=hop_length, x_axis="time", y_axis="hz", cmap=SEQUENTIAL, ax=ax
    )
    fig.colorbar(img, ax=ax, format="%+2.0f dB", pad=0.01)
    ax.set_title(title)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    return fig


def plot_pca_scatter(X_reduced: np.ndarray, labels: np.ndarray, title: str):
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for k in np.unique(labels):
        m = labels == k
        ax.scatter(
            X_reduced[m, 0], X_reduced[m, 1], s=14, alpha=0.55, color=cluster_color(k),
            marker=MARKERS[k % len(MARKERS)], edgecolors="none",
            label=f"Cluster {k} ({m.mean():.0%} of frames)",
        )
    ax.set_title(title)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend(loc="upper right", markerscale=2.5)
    return fig


def plot_variance(cum_var: np.ndarray, n_components: int, title: str):
    fig, ax = plt.subplots(figsize=(7, 4))
    n = np.arange(1, len(cum_var) + 1)
    ax.plot(n, cum_var, color=CATEGORICAL[0], linewidth=2, marker="o", markersize=5)
    ax.axhline(0.95, color=INK_2, linestyle="--", linewidth=1)
    ax.text(n[-1], 0.95, " 95 %", va="center", ha="left", color=INK_2, fontsize=9)
    ax.axvline(n_components, color=AXIS, linewidth=1)
    ax.text(n_components, cum_var.min(), f" {n_components} components kept", color=INK_2, fontsize=9)
    ax.set_xticks(n)
    ax.set_ylim(min(0.5, cum_var.min() - 0.05), 1.02)
    ax.set_title(title)
    ax.set_xlabel("Number of principal components")
    ax.set_ylabel("Cumulative explained variance")
    return fig


def plot_dendrogram(Z: np.ndarray, title: str, p: int = 5):
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.grid(False)
    dendrogram(Z, truncate_mode="level", p=p, ax=ax, link_color_func=lambda _: INK_2, leaf_font_size=8)
    ax.set_title(title)
    ax.set_xlabel("Merged frames (leaf labels show counts in brackets)")
    ax.set_ylabel("Ward distance")
    ax.tick_params(axis="x", colors=INK_2)
    return fig


def plot_mean_heatmap(means: np.ndarray, title: str):
    n_clusters, n_mfcc = means.shape
    fig, ax = plt.subplots(figsize=(10, 1.2 + 0.7 * n_clusters))
    ax.grid(False)
    lim = float(np.abs(means).max())
    sns.heatmap(
        means, cmap=DIVERGING, vmin=-lim, vmax=lim, center=0, ax=ax,
        xticklabels=[f"zH{i}" for i in range(n_mfcc)], yticklabels=[f"Cluster {c}" for c in range(n_clusters)],
        linewidths=2, linecolor="white", cbar_kws={"label": "Mean standardised value"},
    )
    ax.set_title(title)
    ax.set_xlabel("MFCC coefficient")
    ax.set_ylabel("")
    plt.setp(ax.get_yticklabels(), rotation=0)
    return fig


def plot_violins(df: pd.DataFrame, coeffs: list[str], title: str):
    n = len(coeffs)
    fig, axes = plt.subplots(1, n, figsize=(3.4 * n, 4), sharey=True)
    axes = np.atleast_1d(axes)
    clusters = sorted(df["cluster"].unique())
    palette = {c: cluster_color(c) for c in clusters}
    for ax, coeff in zip(axes, coeffs):
        sns.violinplot(
            data=df, x="cluster", y=coeff, hue="cluster", palette=palette, legend=False,
            ax=ax, inner="quartile", linewidth=1, cut=0,
        )
        ax.set_title(coeff)
        ax.set_xlabel("Cluster")
        ax.set_ylabel("Standardised value" if ax is axes[0] else "")
    fig.suptitle(title, fontweight="bold", color=INK)
    fig.tight_layout()
    return fig


def plot_mean_lines(means: np.ndarray, title: str):
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(means.shape[1])
    for k, vec in enumerate(means):
        ax.plot(x, vec, color=cluster_color(k), linewidth=2, label=f"Cluster {k}")
        ax.text(x[-1] + 0.15, vec[-1], f"Cluster {k}", color=cluster_color(k), va="center", fontsize=9)
    ax.axhline(0, color=AXIS, linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels([f"zH{i}" for i in x])
    ax.set_xlim(-0.3, x[-1] + 1.4)
    ax.set_title(title)
    ax.set_xlabel("MFCC coefficient")
    ax.set_ylabel("Mean standardised value")
    ax.legend(loc="upper right")
    return fig
