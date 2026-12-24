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


def plot_timeline(S_db: np.ndarray, sr: int, hop_length: int, strips: dict, names: dict, title: str,
                  fmax: float | None = None):
    """Spectrogram on top, one row per cluster underneath, sharing the time axis.

    ``strips`` maps a strip title (e.g. "Clusters") to a label array; ``names`` maps a
    cluster id to a short description used as the row label.
    """
    n_rows = sum(len(np.unique(l)) for l in strips.values())
    fig = plt.figure(figsize=(11, 4 + 0.32 * n_rows + 0.3 * len(strips)))
    heights = [4] + [0.32 * len(np.unique(l)) + 0.15 for l in strips.values()]
    gs = fig.add_gridspec(len(heights), 1, height_ratios=heights, hspace=0.12)
    ax0 = fig.add_subplot(gs[0])
    ax0.grid(False)
    librosa.display.specshow(S_db, sr=sr, hop_length=hop_length, x_axis="time", y_axis="hz",
                             cmap=SEQUENTIAL, ax=ax0)
    if fmax:
        ax0.set_ylim(0, fmax)
    ax0.set_title(title)
    ax0.set_xlabel("")
    ax0.set_ylabel("Frequency (Hz)")
    ax0.tick_params(labelbottom=False)
    t_end = S_db.shape[1] * hop_length / sr
    for i, (strip_title, labels) in enumerate(strips.items(), start=1):
        ax = fig.add_subplot(gs[i], sharex=ax0)
        ax.grid(False)
        t = np.arange(len(labels)) * hop_length / sr
        clusters = list(np.unique(labels))
        for row, c in enumerate(clusters):
            m = labels == c
            ax.vlines(t[m], row + 0.1, row + 0.9, color=cluster_color(int(c)), linewidth=0.6)
        ax.set_yticks([r + 0.5 for r in range(len(clusters))])
        ax.set_yticklabels([f"{c}: {names.get(int(c), '')}" if strip_title == "Clusters" else
                            names.get((strip_title, int(c)), f"cluster {c}") for c in clusters], fontsize=8.5)
        ax.set_ylim(0, len(clusters))
        ax.set_xlim(0, t_end)
        ax.invert_yaxis()
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        if len(strips) > 1:
            ax.set_ylabel(strip_title, rotation=0, ha="right", va="center", fontsize=9, color=INK)
        last = i == len(strips)
        ax.tick_params(labelbottom=last)
        if last:
            ax.set_xlabel("Time (s)")
            ticks = np.arange(0, t_end + 1, 15)
            ax.set_xticks(ticks)
            ax.set_xticklabels([f"{int(x // 60)}:{int(x % 60):02d}" for x in ticks])
    return fig


def plot_cluster_spectra(freqs: np.ndarray, excess: np.ndarray, names: dict, title: str,
                         bands: list | None = None):
    """Each cluster's mean spectrum relative to the snippet average, in Hz.

    ``bands`` is a list of (lo, hi, label) frequency ranges to shade, e.g. the calls seen
    in the spectrogram.
    """
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for lo, hi, label in bands or []:
        ax.axvspan(lo, hi, color="#efefef", zorder=0)
        ax.text((lo + hi) / 2, 0.98, label, transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=8.5, color=INK_2)
    ax.axhline(0, color=AXIS, linewidth=1)
    for k, vec in enumerate(excess):
        ax.plot(freqs, vec, color=cluster_color(k), linewidth=2, label=f"{k}: {names.get(k, '')}")
    ax.set_xlim(0, freqs[-1])
    ax.set_title(title)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("dB above the snippet's average")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=9)
    return fig


def plot_pca_named(ax, X_reduced: np.ndarray, labels: np.ndarray, names: dict, var_ratio, title: str,
                   color_of=None, legend_loc: str = "upper right"):
    """PCA scatter on a given axis, clusters named in the legend, axes labelled with variance explained."""
    color_of = color_of or cluster_color
    for k in np.unique(labels):
        m = labels == k
        ax.scatter(X_reduced[m, 0], X_reduced[m, 1], s=10, alpha=0.5, color=color_of(int(k)),
                   marker=MARKERS[int(k) % len(MARKERS)], edgecolors="none",
                   label=f"{names.get(int(k), f'cluster {k}')} ({m.mean():.0%})")
    ax.set_title(title)
    ax.set_xlabel(f"PC1 ({var_ratio[0]:.0%} of variance)")
    ax.set_ylabel(f"PC2 ({var_ratio[1]:.0%} of variance)")
    if legend_loc == "below":
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, markerscale=2.2, fontsize=8.5)
    else:
        ax.legend(loc=legend_loc, markerscale=2.2, fontsize=8.5)


def plot_dendrogram_story(Z: np.ndarray, labels: np.ndarray, cuts: list, title: str, p: int = 5):
    """Truncated dendrogram with links coloured by cluster and the cuts that produce 2, 3, 4 ... groups.

    ``labels`` are the cluster labels of the original observations (same order as the linkage input).
    ``cuts`` is a list of (n_groups, text) annotations, e.g. (2, "background | calls").
    A link is coloured with its cluster's colour when every frame below it is in one cluster, else grey.
    """
    n = len(labels)
    node = np.empty(2 * n - 1, dtype=int)
    node[:n] = labels
    for i, (a, b, *_rest) in enumerate(Z):
        a, b = int(a), int(b)
        node[n + i] = node[a] if node[a] == node[b] else -1
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.grid(False)
    dendrogram(Z, truncate_mode="level", p=p, ax=ax, no_labels=True,
               link_color_func=lambda i: cluster_color(node[i]) if node[i] >= 0 else INK_2)
    heights = Z[:, 2]
    for k, text in cuts:
        y = (heights[-(k - 1)] + heights[-k]) / 2  # between the merges that leave k and k-1 groups
        ax.axhline(y, color=AXIS, linestyle="--", linewidth=1)
        ax.text(ax.get_xlim()[1], y, f"  {k} groups: {text}", va="center", ha="left", fontsize=9, color=INK)
    ax.set_title(title)
    ax.set_ylabel("Ward merge distance")
    ax.set_xlabel("Frames, merged bottom-up (truncated); colour = cluster")
    return fig
