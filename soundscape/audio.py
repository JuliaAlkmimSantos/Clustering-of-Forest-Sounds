"""Turn cluster labels back into something you can listen to."""
from __future__ import annotations

import numpy as np
import soundfile as sf

from .features import HOP_LENGTH, WIN_LENGTH


def _runs(indices: np.ndarray):
    """Split sorted frame indices into runs of consecutive frames."""
    if len(indices) == 0:
        return
    start = prev = int(indices[0])
    for i in indices[1:]:
        i = int(i)
        if i == prev + 1:
            prev = i
            continue
        yield start, prev
        start = prev = i
    yield start, prev


def cluster_audio(
    y: np.ndarray,
    labels: np.ndarray,
    cluster_id: int,
    hop_length: int = HOP_LENGTH,
    win_length: int = WIN_LENGTH,
    contiguous: bool = True,
) -> np.ndarray:
    """Concatenate the audio of every frame assigned to ``cluster_id``.

    With ``contiguous=True`` (default) consecutive frames are merged into one
    continuous segment, so the result plays in real time. With ``False`` each
    overlapping window is appended on its own, as in the original notebook,
    which stretches the audio by roughly ``win_length / hop_length``.
    """
    indices = np.where(labels == cluster_id)[0]
    pieces = []
    if contiguous:
        for start, end in _runs(indices):
            a = start * hop_length
            b = min(end * hop_length + win_length, len(y))
            pieces.append(y[a:b])
    else:
        for i in indices:
            a = int(i) * hop_length
            pieces.append(y[a : min(a + win_length, len(y))])
    return np.concatenate(pieces) if pieces else np.zeros(0, dtype=y.dtype)


def write_wav(path, y: np.ndarray, sr: int) -> None:
    sf.write(str(path), y, sr, subtype="PCM_16")
