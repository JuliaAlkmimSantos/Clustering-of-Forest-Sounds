"""Turn clusters into statements about the sound: which frequencies, when, how regular.

These functions translate abstract MFCC clusters back into the units a listener
uses (Hz, seconds), so that a cluster can be matched to a call seen in the
spectrogram.
"""
from __future__ import annotations

import numpy as np
import librosa

from .features import HOP_LENGTH, N_FFT


def power_spectrogram(y: np.ndarray, n_fft: int = N_FFT, hop_length: int = HOP_LENGTH) -> np.ndarray:
    return np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length)) ** 2


def frame_times(n_frames: int, sr: int, hop_length: int = HOP_LENGTH) -> np.ndarray:
    return np.arange(n_frames) * hop_length / sr


def cluster_spectra(S: np.ndarray, sr: int, labels: np.ndarray, n_fft: int = N_FFT):
    """Mean spectrum of each cluster, in dB above the snippet's average spectrum.

    Returns ``(freqs, excess)`` with ``excess`` shaped (n_clusters, n_freqs).
    A peak at 3.2 kHz means that cluster's frames are louder than usual at 3.2 kHz.
    """
    n = min(S.shape[1], len(labels))
    S_db = 10 * np.log10(S[:, :n] + 1e-12)
    overall = S_db.mean(axis=1)
    excess = np.stack([S_db[:, labels[:n] == c].mean(axis=1) - overall for c in np.unique(labels)])
    return librosa.fft_frequencies(sr=sr, n_fft=n_fft), excess


def band_energy_db(S: np.ndarray, freqs: np.ndarray, band: tuple[float, float]) -> np.ndarray:
    lo, hi = band
    return 10 * np.log10(S[(freqs >= lo) & (freqs < hi)].sum(axis=0) + 1e-12)


def band_capture(S: np.ndarray, freqs: np.ndarray, labels: np.ndarray, band, percentile: float = 95) -> dict[int, float]:
    """Of the loudest frames in ``band`` (top 5 % by default), the share that falls in each cluster."""
    e = band_energy_db(S, freqs, band)
    n = min(len(e), len(labels))
    loud = e[:n] > np.percentile(e[:n], percentile)
    return {int(c): round(float(np.mean(labels[:n][loud] == c)), 3) for c in np.unique(labels)}


def occupancy(labels: np.ndarray, sr: int, bin_s: float = 5.0, hop_length: int = HOP_LENGTH):
    """Share of frames in each cluster per time bin. Returns ``(bin_starts, shares)``, shares (n_clusters, n_bins)."""
    t = frame_times(len(labels), sr, hop_length)
    edges = np.arange(0, t[-1] + bin_s, bin_s)
    idx = np.digitize(t, edges) - 1
    shares = np.zeros((len(np.unique(labels)), len(edges) - 1))
    for b in range(len(edges) - 1):
        m = idx == b
        if m.any():
            for c in np.unique(labels):
                shares[c, b] = np.mean(labels[m] == c)
    return edges[:-1], shares


def bursts(labels: np.ndarray, cluster: int, sr: int, min_gap_s: float = 2.0, min_frames: int = 20,
           hop_length: int = HOP_LENGTH) -> list[tuple[float, float]]:
    """Group frames of one cluster into bursts separated by at least ``min_gap_s``.

    Returns (start, end) times in seconds for bursts with at least ``min_frames`` frames,
    which is how a repeating call shows up.
    """
    t = frame_times(len(labels), sr, hop_length)[labels == cluster]
    if len(t) == 0:
        return []
    out, start, prev, count = [], t[0], t[0], 1
    for x in t[1:]:
        if x - prev > min_gap_s:
            if count >= min_frames:
                out.append((round(float(start), 2), round(float(prev), 2)))
            start, count = x, 0
        prev, count = x, count + 1
    if count >= min_frames:
        out.append((round(float(start), 2), round(float(prev), 2)))
    return out


def pulse_period_ms(S: np.ndarray, freqs: np.ndarray, sr: int, band, t0: float = 0.0, t1: float | None = None,
                    hop_length: int = HOP_LENGTH, max_ms: float = 1500) -> tuple[float, float]:
    """Dominant repetition period of energy in ``band`` between t0 and t1, from the autocorrelation.

    Returns ``(period_ms, correlation)``. Resolution is one hop (10 ms at 8 kHz).
    """
    e = band_energy_db(S, freqs, band)
    t = frame_times(len(e), sr, hop_length)
    seg = e[(t >= t0) & (t < (t1 if t1 is not None else t[-1] + 1))]
    seg = seg - seg.mean()
    ac = np.correlate(seg, seg, "full")[len(seg) - 1 :]
    ac = ac / ac[0]
    hop_ms = 1000 * hop_length / sr
    lo, hi = 3, min(len(ac) - 1, int(max_ms / hop_ms))
    lag = int(np.argmax(ac[lo:hi]) + lo)
    return round(lag * hop_ms, 1), round(float(ac[lag]), 2)
