"""What made the clustering better or worse?

Compares the notebook method with three changes, on both snippets:
- adding delta MFCCs (how each coefficient changes from frame to frame)
- adding 100 ms of context to each frame (average of 10 neighbouring frames)
- k-means instead of Ward agglomerative clustering

Scores: silhouette (separation), ARI between the full run and minute 2 clustered alone
(stability), and the share of the target call's loudest frames that land in one cluster
other than the largest, background cluster (capture). Writes results/method_comparison.json.

Run from the repository root:  python scripts/compare_methods.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import librosa
from scipy.ndimage import uniform_filter1d
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from soundscape import features, interpret  # noqa: E402
from reproduce import CONFIGS  # noqa: E402
from findings import DAY_BANDS, NIGHT_BANDS  # noqa: E402

VARIANTS = [
    ("Notebook method (MFCC, Ward)", "mfcc", "ward"),
    ("Add delta MFCCs", "delta", "ward"),
    ("Add 100 ms context", "context", "ward"),
    ("K-means instead of Ward", "mfcc", "kmeans"),
]


def build(y, sr, kind):
    m = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13, n_fft=features.N_FFT,
                             hop_length=features.HOP_LENGTH, win_length=features.WIN_LENGTH)
    if kind == "delta":
        m = np.vstack([m, librosa.feature.delta(m)])
    X = m.T
    if kind == "context":
        X = uniform_filter1d(X, size=10, axis=0)
    return StandardScaler().fit_transform(X)


def cluster(X, n_components, k, algo):
    Xr = PCA(min(n_components, X.shape[1])).fit_transform(X)
    model = AgglomerativeClustering(k) if algo == "ward" else KMeans(k, n_init=10, random_state=0)
    return Xr, model.fit_predict(Xr)


def main() -> None:
    rng = np.random.default_rng(0)
    targets = {"night": {"1.7 kHz caller": NIGHT_BANDS["late caller"]},
               "day": {"high call": DAY_BANDS["high call"], "low call": DAY_BANDS["low call"]}}
    out = []
    for cfg in CONFIGS:
        y, sr = features.load_snippet(cfg.path)
        S = interpret.power_spectrogram(y)
        freqs = librosa.fft_frequencies(sr=sr, n_fft=features.N_FFT)
        for label, kind, algo in VARIANTS:
            X = build(y, sr, kind)
            nc = cfg.n_components if kind != "delta" else 20
            Xr, L = cluster(X, nc, cfg.n_clusters, algo)
            idx = rng.choice(len(L), 5000, replace=False)
            half = len(L) // 2
            _, L2 = cluster(X[half:], nc, cfg.n_clusters, algo)
            row = {
                "snippet": cfg.name,
                "method": label,
                "silhouette": round(float(silhouette_score(Xr[idx], L[idx])), 2),
                "stability_ari": round(float(adjusted_rand_score(L[half:], L2)), 2),
            }
            for name, band in targets[cfg.name].items():
                shares = interpret.band_capture(S, freqs, L, band)
                background = int(np.argmax(np.bincount(L)))  # the largest cluster
                best = max((c for c in shares if c != background), key=lambda c: shares[c])
                row[f"capture_{name}"] = shares[best]
                row[f"capturing_cluster_size_{name}"] = round(float(np.mean(L == best)), 3)
            out.append(row)
            print(row)
    (ROOT / "results/method_comparison.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
