"""The evidence behind the README's conclusions.

For each snippet: which frequencies each cluster is loud at, when each cluster occurs,
whether clusters capture the calls visible in the spectrogram, and how regular the calls are.
Writes results/findings.json and the timeline and cluster-spectrum figures.

Run from the repository root:  python scripts/findings.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from soundscape import cluster_snippet, clustering, features, interpret, plots  # noqa: E402
from reproduce import CONFIGS  # noqa: E402

# Frequency bands of the sounds visible in the spectrograms (Hz).
DAY_BANDS = {"high call": (3000, 3600), "low call": (1000, 1500)}
NIGHT_BANDS = {"insect chorus": (2000, 2800), "late caller": (1600, 1900)}

# Interpretation of each cluster, checked against the numbers this script prints.
DAY_NAMES = {0: "low call, lower end + 2 kHz lead note", 1: "low call, upper part", 2: "high call", 3: "background"}
NIGHT_NAMES = {0: "insect chorus (background)", 1: "1.7 kHz pulsing caller"}


def minor_as_one(labels: np.ndarray) -> np.ndarray:
    """Two-cluster labels with the smaller cluster numbered 1, so runs can be compared."""
    return labels if np.sum(labels == 1) <= np.sum(labels == 0) else 1 - labels


def peaks(freqs: np.ndarray, excess: np.ndarray, floor_hz: float = 300) -> dict[int, float]:
    """Frequency where each cluster rises most above the average, ignoring the low hum below ``floor_hz``."""
    keep = freqs > floor_hz
    return {k: float(freqs[keep][np.argmax(vec[keep])]) for k, vec in enumerate(excess)}


def per_10s(labels: np.ndarray, cluster: int, sr: int) -> list[float]:
    t = interpret.frame_times(len(labels), sr)
    return [round(float(np.mean(labels[(t >= s) & (t < s + 10)] == cluster)), 2) for s in range(0, 120, 10)]


def day(cfg) -> dict:
    r = cluster_snippet(cfg)
    S = interpret.power_spectrogram(r.y)
    freqs, excess = interpret.cluster_spectra(S, r.sr, r.labels)
    capture = {name: interpret.band_capture(S, freqs, r.labels, band) for name, band in DAY_BANDS.items()}
    high_bursts = interpret.bursts(r.labels, 2, r.sr)
    low_bursts = interpret.bursts(r.labels, 1, r.sr)
    starts = [b[0] for b in high_bursts]
    plots.style()
    S_db = features.spectrogram_db(r.y)
    fig = plots.plot_timeline(S_db, r.sr, features.HOP_LENGTH, {"Clusters": r.labels}, DAY_NAMES,
                              "Day, 07:51: when each cluster occurs")
    fig.savefig(ROOT / "figures/day_timeline.png", bbox_inches="tight")
    plt.close(fig)
    fig = plots.plot_cluster_spectra(freqs, excess, DAY_NAMES, "Day: what each cluster sounds like, in Hz",
                                     bands=[(*DAY_BANDS["low call"], "low call"), (*DAY_BANDS["high call"], "high call")])
    fig.savefig(ROOT / "figures/day_cluster_spectra.png", bbox_inches="tight")
    plt.close(fig)

    Z = clustering.linkage_matrix(r.X_reduced)
    fig = plots.plot_dendrogram_story(
        Z, r.labels,
        [(2, "background | all calls"), (3, "high call | low call"), (4, "low call splits into two halves")],
        "Dawn: the cluster tree is a hierarchy of sounds")
    fig.savefig(ROOT / "figures/day_dendrogram_story.png", bbox_inches="tight")
    plt.close(fig)
    split_order = {}
    from scipy.cluster.hierarchy import fcluster
    for k in (2, 3, 4):
        cut = fcluster(Z, k, "maxclust")
        split_order[k] = [sorted(int(x) for x in np.unique(r.labels[cut == g])) for g in np.unique(cut)]

    var = PCA().fit(r.X).explained_variance_ratio_
    fig, ax = plt.subplots(figsize=(7.5, 6))
    plots.plot_pca_named(ax, r.X_reduced, r.labels, DAY_NAMES, var,
                         "Dawn: frames on the first two principal components", legend_loc="below")
    fig.savefig(ROOT / "figures/day_pca_story.png", bbox_inches="tight")
    plt.close(fig)
    return {
        "tree_splits": split_order,
        "pc1_pc2_variance": round(float(var[:2].sum()), 3),
        "snippet": "day",
        "cluster_names": DAY_NAMES,
        "share_of_frames": {int(c): round(float(np.mean(r.labels == c)), 3) for c in np.unique(r.labels)},
        "peak_frequency_hz": peaks(freqs, excess),
        "loud_frames_captured": capture,
        "high_call_bursts_s": high_bursts,
        "high_call_interval_s": round(float(np.median(np.diff(starts))), 1) if len(starts) > 1 else None,
        "low_call_bursts_s": low_bursts,
        "low_call_interval_s": round(float(np.median(np.diff([b[0] for b in low_bursts]))), 1) if len(low_bursts) > 1 else None,
    }


def night(cfg) -> dict:
    r = cluster_snippet(cfg)
    ctx_cfg = type(cfg)(**{**cfg.__dict__, "context_frames": 10})
    r_ctx = cluster_snippet(ctx_cfg)
    base, ctx = minor_as_one(r.labels), minor_as_one(r_ctx.labels)
    S = interpret.power_spectrogram(r.y)
    freqs, excess = interpret.cluster_spectra(S, r.sr, base)
    late = interpret.band_energy_db(S, freqs, NIGHT_BANDS["late caller"])
    t = interpret.frame_times(len(late), r.sr)
    period_ms, corr = interpret.pulse_period_ms(S, freqs, r.sr, NIGHT_BANDS["late caller"], t0=90)
    plots.style()
    S_db = features.spectrogram_db(r.y)
    names = {("Notebook method", 0): "background", ("Notebook method", 1): "pulsing caller",
             ("With 100 ms context", 0): "background", ("With 100 ms context", 1): "pulsing caller"}
    fig = plots.plot_timeline(S_db, r.sr, features.HOP_LENGTH,
                              {"Notebook method": base, "With 100 ms context": ctx}, names,
                              "Night, 20:08: a second caller near 1.7 kHz starts at about 1:30")
    fig.savefig(ROOT / "figures/night_timeline.png", bbox_inches="tight")
    plt.close(fig)
    fig = plots.plot_cluster_spectra(freqs, excess, NIGHT_NAMES, "Night: what each cluster sounds like, in Hz",
                                     bands=[(*NIGHT_BANDS["late caller"], "1.7 kHz caller"),
                                            (*NIGHT_BANDS["insect chorus"], "insect chorus")])
    fig.savefig(ROOT / "figures/night_cluster_spectra.png", bbox_inches="tight")
    plt.close(fig)

    var_base = PCA().fit(r.X).explained_variance_ratio_
    var_ctx = PCA().fit(r_ctx.X).explained_variance_ratio_
    two = {0: "background", 1: "pulsing caller"}
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    plots.plot_pca_named(axes[0], r.X_reduced, base, two, var_base, "Notebook method: caller overlaps the chorus")
    plots.plot_pca_named(axes[1], r_ctx.X_reduced * np.sign(r_ctx.X_reduced[ctx == 1, 0].mean()), ctx, two,
                         var_ctx, "With 100 ms context: caller pulls away")
    fig.suptitle("Night: frames on the first two principal components", fontweight="bold", color=plots.INK)
    fig.tight_layout()
    fig.savefig(ROOT / "figures/night_pca_context.png", bbox_inches="tight")
    plt.close(fig)
    return {
        "pc1_pc2_variance": {"notebook_method": round(float(var_base[:2].sum()), 3),
                             "with_100ms_context": round(float(var_ctx[:2].sum()), 3)},
        "snippet": "night",
        "cluster_names": NIGHT_NAMES,
        "share_of_frames": {int(c): round(float(np.mean(base == c)), 3) for c in (0, 1)},
        "peak_frequency_hz": peaks(freqs, excess),
        "caller_band_db_per_10s": [round(float(late[(t >= s) & (t < s + 10)].mean()), 1) for s in range(0, 120, 10)],
        "caller_pulse_period_ms_after_90s": period_ms,
        "caller_pulse_autocorrelation": corr,
        "caller_cluster_share_per_10s": {"notebook_method": per_10s(base, 1, r.sr),
                                         "with_100ms_context": per_10s(ctx, 1, r.sr)},
    }


def main() -> None:
    out = {"night": night(CONFIGS[0]), "day": day(CONFIGS[1])}
    (ROOT / "results/findings.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
