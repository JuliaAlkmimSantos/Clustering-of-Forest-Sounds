"""Are the clusters separated enough to become classes for a classifier?

Four checks per snippet, written to results/separation.json:
- silhouette (-1..1, above ~0.5 means clearly separated groups) and Davies-Bouldin (lower is better)
- events: runs of consecutive frames in the same cluster; real calls last tens to hundreds of ms
- stability: re-cluster the second minute on its own and compare with the full-run labels (ARI, 1 = identical)
- learnability: a logistic regression trained on minute 1 predicts minute-2 cluster labels.
  This only shows the clusters are consistent, not that they are species: the labels come from the same features.

Run from the repository root:  python scripts/separation_check.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from soundscape import cluster_snippet  # noqa: E402
from reproduce import CONFIGS  # noqa: E402

FRAME_MS = 10  # hop of 80 samples at 8 kHz


def run_lengths(labels: np.ndarray, cluster: int) -> np.ndarray:
    runs, n = [], 0
    for v in labels:
        if v == cluster:
            n += 1
        elif n:
            runs.append(n)
            n = 0
    if n:
        runs.append(n)
    return np.array(runs)


def check(cfg) -> dict:
    r = cluster_snippet(cfg)
    X, L = r.X_reduced, r.labels
    sample = np.random.default_rng(0).choice(len(L), min(5000, len(L)), replace=False)
    half = len(L) // 2
    clf = LogisticRegression(max_iter=2000).fit(r.X[:half], L[:half])
    L2 = AgglomerativeClustering(n_clusters=cfg.n_clusters).fit_predict(PCA(cfg.n_components).fit_transform(r.X[half:]))
    events = {}
    for c in np.unique(L):
        runs = run_lengths(L, int(c))
        events[str(int(c))] = {
            "events": int(len(runs)),
            "median_ms": float(np.median(runs) * FRAME_MS),
            "p90_ms": float(np.percentile(runs, 90) * FRAME_MS),
            "single_frame_share": round(float(np.mean(runs == 1)), 3),
        }
    return {
        "name": cfg.name,
        "silhouette": round(float(silhouette_score(X[sample], L[sample])), 3),
        "davies_bouldin": round(float(davies_bouldin_score(X, L)), 2),
        "stability_ari_minute2": round(float(adjusted_rand_score(L[half:], L2)), 2),
        "learnability_minute1_to_minute2": round(float(clf.score(r.X[half:], L[half:])), 3),
        "events": events,
    }


def main() -> None:
    out = [check(cfg) for cfg in CONFIGS]
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/separation.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    for s in out:
        print(f"{s['name']}: silhouette {s['silhouette']}, Davies-Bouldin {s['davies_bouldin']}, "
              f"stability ARI {s['stability_ari_minute2']}, learnability {s['learnability_minute1_to_minute2']:.1%}")
        for c, e in s["events"].items():
            print(f"   cluster {c}: {e['events']} events, median {e['median_ms']:.0f} ms, "
                  f"p90 {e['p90_ms']:.0f} ms, single-frame {e['single_frame_share']:.0%}")


if __name__ == "__main__":
    main()
