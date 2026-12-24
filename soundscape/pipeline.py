"""One call from an audio snippet to clusters, figures, cluster audio and a summary."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from . import audio, clustering, features, plots


@dataclass
class SnippetConfig:
    name: str
    path: str
    offset: float = 0.0
    duration: float | None = None
    n_components: int = 11
    n_clusters: int = 2
    n_mfcc: int = features.N_MFCC
    n_fft: int = features.N_FFT
    hop_length: int = features.HOP_LENGTH
    win_length: int = features.WIN_LENGTH
    top_coefficients: int = 5
    context_frames: int = 0  # 0 = original notebook; 10 = 100 ms of context per frame


@dataclass
class ClusterResult:
    config: SnippetConfig
    y: np.ndarray
    sr: int
    X: np.ndarray
    X_reduced: np.ndarray
    labels: np.ndarray
    cumulative_variance: np.ndarray
    means: np.ndarray
    top_coefficients: list[str]
    cluster_audio: dict[int, np.ndarray] = field(default_factory=dict)

    def summary(self) -> dict:
        n = len(self.labels)
        clusters = []
        for k in np.unique(self.labels):
            frames = int((self.labels == k).sum())
            clusters.append(
                {
                    "id": int(k),
                    "frames": frames,
                    "share_of_frames": round(frames / n, 4),
                    "audio_seconds": round(len(self.cluster_audio.get(int(k), [])) / self.sr, 2),
                    "mean_mfcc": [round(float(v), 3) for v in self.means[k]],
                }
            )
        return {
            "name": self.config.name,
            "source": Path(self.config.path).name,
            "offset_s": self.config.offset,
            "duration_s": round(len(self.y) / self.sr, 2),
            "sample_rate": self.sr,
            "frames": n,
            "frame_params": {
                "n_mfcc": self.config.n_mfcc,
                "n_fft": self.config.n_fft,
                "hop_length": self.config.hop_length,
                "win_length": self.config.win_length,
            },
            "context_frames": self.config.context_frames,
            "pca_components": self.config.n_components,
            "variance_explained_by_kept_components": round(float(self.cumulative_variance[self.config.n_components - 1]), 4),
            "n_clusters": self.config.n_clusters,
            "most_discriminative_coefficients": self.top_coefficients,
            "clusters": clusters,
        }


def cluster_snippet(cfg: SnippetConfig) -> ClusterResult:
    y, sr = features.load_snippet(cfg.path, offset=cfg.offset, duration=cfg.duration)
    X, _, _ = features.mfcc_features(
        y, sr, n_mfcc=cfg.n_mfcc, n_fft=cfg.n_fft, hop_length=cfg.hop_length, win_length=cfg.win_length,
        context_frames=cfg.context_frames,
    )
    X_reduced, labels, _ = clustering.reduce_and_cluster(X, cfg.n_components, cfg.n_clusters)
    result = ClusterResult(
        config=cfg,
        y=y,
        sr=sr,
        X=X,
        X_reduced=X_reduced,
        labels=labels,
        cumulative_variance=clustering.cumulative_variance(X),
        means=clustering.cluster_means(X, labels),
        top_coefficients=clustering.discriminative_coefficients(X, labels, cfg.top_coefficients),
    )
    for k in np.unique(labels):
        result.cluster_audio[int(k)] = audio.cluster_audio(
            y, labels, int(k), hop_length=cfg.hop_length, win_length=cfg.win_length
        )
    return result


def export(result: ClusterResult, figures_dir, audio_dir, results_dir) -> dict:
    """Write every figure, one WAV per cluster and a JSON summary. Returns the summary."""
    figures_dir, audio_dir, results_dir = Path(figures_dir), Path(audio_dir), Path(results_dir)
    for d in (figures_dir, audio_dir, results_dir):
        d.mkdir(parents=True, exist_ok=True)
    cfg, name = result.config, result.config.name
    label = name.capitalize()
    plots.style()

    S_db = features.spectrogram_db(result.y, n_fft=cfg.n_fft, hop_length=cfg.hop_length)
    figs = {
        "spectrogram": plots.plot_spectrogram(S_db, result.sr, cfg.hop_length, f"{label} snippet: spectrogram"),
        "pca_clusters": plots.plot_pca_scatter(result.X_reduced, result.labels, f"{label}: agglomerative clusters on MFCC frames"),
        "pca_variance": plots.plot_variance(result.cumulative_variance, cfg.n_components, f"{label}: variance explained by PCA components"),
        "dendrogram": plots.plot_dendrogram(clustering.linkage_matrix(result.X_reduced), f"{label}: Ward dendrogram (truncated)"),
        "mfcc_heatmap": plots.plot_mean_heatmap(result.means, f"{label}: mean MFCC per cluster"),
        "violins": plots.plot_violins(
            clustering.frames_dataframe(result.X, result.labels), result.top_coefficients,
            f"{label}: coefficients that separate the clusters most",
        ),
        "mfcc_lines": plots.plot_mean_lines(result.means, f"{label}: mean MFCC shape per cluster"),
    }
    for key, fig in figs.items():
        fig.savefig(figures_dir / f"{name}_{key}.png", bbox_inches="tight")
        plt.close(fig)

    for k, clip in result.cluster_audio.items():
        audio.write_wav(audio_dir / f"{name}_cluster{k}.wav", clip, result.sr)

    summary = result.summary()
    summary["figures"] = {key: f"{figures_dir.name}/{name}_{key}.png" for key in figs}
    summary["audio"] = {str(k): f"{audio_dir.name}/{name}_cluster{k}.wav" for k in result.cluster_audio}
    (results_dir / f"{name}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
