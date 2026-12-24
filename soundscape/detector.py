"""Turn the clusters into a call detector that can scan a whole recording.

The clusters found in the two analysed windows become five named classes. A
classifier learns them from MFCC frames with 100 ms of context, and a distance
check rejects frames that look like none of them ("other"), so rain, wind or
animals never seen in training are not forced into a class.

Frame-level predictions are smoothed and grouped into events, which are counted
per hour.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import librosa
import soundfile as sf
from scipy.ndimage import median_filter, uniform_filter1d
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .features import HOP_LENGTH, N_FFT, N_MFCC, WIN_LENGTH

OTHER = "other"
CONTEXT_FRAMES = 10


def raw_features(y: np.ndarray, sr: int, context_frames: int = CONTEXT_FRAMES) -> np.ndarray:
    """MFCC frames averaged over ``context_frames`` neighbours, not yet standardised."""
    m = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=WIN_LENGTH)
    X = m.T
    if context_frames > 1:
        X = uniform_filter1d(X, size=context_frames, axis=0)
    return X


@dataclass
class CallDetector:
    classes: list[str]
    call_classes: list[str]
    scaler: StandardScaler
    model: LogisticRegression
    means: np.ndarray            # per class, in scaled space
    inv_covs: np.ndarray         # per class
    thresholds: np.ndarray       # Mahalanobis distance accepted per class
    min_probability: float = 0.8

    @classmethod
    def fit(cls, X: np.ndarray, y: np.ndarray, classes: list[str], call_classes: list[str],
            reject_percentile: float = 99.0, min_probability: float = 0.8) -> "CallDetector":
        scaler = StandardScaler().fit(X)
        Z = scaler.transform(X)
        model = LogisticRegression(max_iter=3000).fit(Z, y)
        means, inv_covs, thresholds = [], [], []
        for k in range(len(classes)):
            Zk = Z[y == k]
            mu = Zk.mean(axis=0)
            cov = np.cov(Zk, rowvar=False) + 1e-3 * np.eye(Z.shape[1])
            inv = np.linalg.inv(cov)
            d = np.sqrt(np.einsum("ij,jk,ik->i", Zk - mu, inv, Zk - mu))
            means.append(mu)
            inv_covs.append(inv)
            thresholds.append(np.percentile(d, reject_percentile))
        return cls(classes, call_classes, scaler, model, np.array(means), np.array(inv_covs),
                   np.array(thresholds), min_probability)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Class index per frame, or -1 for "other"."""
        Z = self.scaler.transform(X)
        proba = self.model.predict_proba(Z)
        k = proba.argmax(axis=1)
        diff = Z - self.means[k]
        d = np.sqrt(np.einsum("ij,ijk,ik->i", diff, self.inv_covs[k], diff))
        out = k.copy()
        out[d > self.thresholds[k]] = -1
        is_call = np.isin(k, [self.classes.index(c) for c in self.call_classes])
        out[is_call & (proba.max(axis=1) < self.min_probability)] = -1
        return out


def smooth(pred: np.ndarray, frames: int = 9) -> np.ndarray:
    """Majority-like smoothing of frame labels (median filter on the class index)."""
    return median_filter(pred, size=frames, mode="nearest")


def events(pred: np.ndarray, k: int, sr: int, t0: float = 0.0, min_s: float = 0.15, merge_gap_s: float = 0.5):
    """(start, end) seconds of runs of class ``k`` lasting at least ``min_s``, merging gaps under ``merge_gap_s``."""
    hop_s = HOP_LENGTH / sr
    idx = np.flatnonzero(pred == k)
    if len(idx) == 0:
        return []
    runs, start, prev = [], idx[0], idx[0]
    for i in idx[1:]:
        if (i - prev) * hop_s > merge_gap_s:
            runs.append((start, prev))
            start = i
        prev = i
    runs.append((start, prev))
    return [(t0 + a * hop_s, t0 + (b + 1) * hop_s) for a, b in runs if (b - a + 1) * hop_s >= min_s]


def scan(path: str, detector: CallDetector, chunk_s: float = 60.0, progress=None):
    """Run the detector over a whole file in chunks.

    Returns ``(pred, sr)``: one smoothed label per 10 ms frame for the whole recording.
    """
    info = sf.info(path)
    sr = info.samplerate
    frames_per_chunk = int(chunk_s * sr)
    preds = []
    with sf.SoundFile(path) as f:
        n_chunks = int(np.ceil(info.frames / frames_per_chunk))
        for i in range(n_chunks):
            y = f.read(frames_per_chunk, dtype="float32")
            if len(y) < WIN_LENGTH:
                break
            p = detector.predict(raw_features(y, sr))
            # librosa centres frames, giving one extra frame per chunk; drop it so chunks tile exactly
            preds.append(p[: int(np.ceil(len(y) / HOP_LENGTH))] if len(p) > len(y) // HOP_LENGTH else p)
            if progress:
                progress(i + 1, n_chunks)
    return smooth(np.concatenate(preds)), sr
