"""Loading audio snippets and turning them into features.

Frame parameters follow the original analysis: at 8 kHz a 200-sample window
is 25 ms and an 80-sample hop is 10 ms, which is short enough to separate
individual insect pulses and bird syllables.
"""
from __future__ import annotations

import numpy as np
import librosa
from sklearn.preprocessing import StandardScaler

N_FFT = 256
HOP_LENGTH = 80
WIN_LENGTH = 200
N_MFCC = 13


def load_snippet(path, offset: float = 0.0, duration: float | None = None, sr: int | None = None):
    """Load a slice of a recording. ``sr=None`` keeps the file's own sample rate."""
    y, sr = librosa.load(path, sr=sr, offset=offset, duration=duration)
    return y, int(sr)


def spectrogram_db(y: np.ndarray, n_fft: int = N_FFT, hop_length: int = HOP_LENGTH) -> np.ndarray:
    """Magnitude spectrogram in dB, referenced to the loudest bin of this snippet."""
    D = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length))
    return librosa.amplitude_to_db(D, ref=np.max)


def mfcc_features(
    y: np.ndarray,
    sr: int,
    n_mfcc: int = N_MFCC,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
    win_length: int = WIN_LENGTH,
):
    """MFCCs per frame, standardised so every coefficient has mean 0 and unit variance.

    Returns ``(X, mfcc, scaler)`` where ``X`` has shape (frames, n_mfcc) and
    ``mfcc`` is librosa's raw (n_mfcc, frames) matrix.
    """
    mfcc = librosa.feature.mfcc(
        y=y, sr=sr, n_mfcc=n_mfcc, n_fft=n_fft, hop_length=hop_length, win_length=win_length
    )
    scaler = StandardScaler()
    X = scaler.fit_transform(mfcc.T)
    return X, mfcc, scaler
