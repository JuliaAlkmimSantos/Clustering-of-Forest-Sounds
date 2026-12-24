"""Line BirdNET's suggestions up with the calls the clustering found.

Reads results/birdnet_snippets.csv (written by birdnet_check.py) and results/findings.json (written by
findings.py), so it needs neither BirdNET nor TensorFlow. Writes figures/birdnet_day.png,
figures/birdnet_night.png and results/birdnet_vs_clusters.json.

Run from the repository root:  python scripts/birdnet_figures.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import librosa.display

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from soundscape import features, plots  # noqa: E402

SNIPPETS = {
    "day": ("day_20171105_offset42200s_120s", "Dawn, 07:51: BirdNET's suggestions against the calls the clustering found"),
    "night": ("night_20171105_offset60s_120s", "Night, 20:08: BirdNET's suggestions against the calls the clustering found"),
}
# One fixed colour per species across both figures, after the cluster colours (0-2) and skipping
# slot 5, a green too close to the high-call cluster's.
SPECIES_COLOR = {"Red-billed Dwarf Hornbill": plots.CATEGORICAL[3], "Eurasian Scops-Owl": plots.CATEGORICAL[4],
                 "African Wood-Owl": plots.CATEGORICAL[6]}
NIGHT_CALLER_FROM_S = 90.0  # the 1.7 kHz caller is present from 1:30 (Finding 2)


def overlap(a: tuple[float, float], b: tuple[float, float]) -> float:
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))


def figure(y, sr, calls: dict, dets: pd.DataFrame, title: str):
    """Spectrogram, then the clustering's call rows, then BirdNET confidence per 3 s window."""
    S_db = features.spectrogram_db(y)
    t_end = len(y) / sr
    fig = plt.figure(figsize=(11, 4 + 0.35 * len(calls) + 2.2))
    gs = fig.add_gridspec(3, 1, height_ratios=[4, 0.35 * len(calls) + 0.15, 2.2], hspace=0.14)
    ax0 = fig.add_subplot(gs[0])
    ax0.grid(False)
    librosa.display.specshow(S_db, sr=sr, hop_length=features.HOP_LENGTH, x_axis="time", y_axis="hz",
                             cmap=plots.SEQUENTIAL, ax=ax0)
    ax0.set_title(title)
    ax0.set_xlabel("")
    ax0.set_ylabel("Frequency (Hz)")
    ax0.tick_params(labelbottom=False)

    ax1 = fig.add_subplot(gs[1], sharex=ax0)
    ax1.grid(False)
    for row, (name, (color, spans)) in enumerate(calls.items()):
        for s, e in spans:
            ax1.add_patch(plt.Rectangle((s, row + 0.15), e - s, 0.7, color=color, linewidth=0))
    ax1.set_yticks([r + 0.5 for r in range(len(calls))])
    ax1.set_yticklabels(list(calls), fontsize=8.5)
    ax1.set_ylim(0, len(calls))
    ax1.invert_yaxis()
    ax1.spines["left"].set_visible(False)
    ax1.tick_params(axis="y", length=0)
    ax1.tick_params(axis="x", labelbottom=False)
    ax1.set_ylabel("Clustering", rotation=0, ha="right", va="center", fontsize=9, color=plots.INK)

    ax2 = fig.add_subplot(gs[2], sharex=ax0)
    species = list(dict.fromkeys(dets["common_name"]))  # fixed order: first appearance
    for sp in species:
        d = dets[dets["common_name"] == sp]
        ax2.bar(d["start_s"] + 0.1, d["confidence"], width=d["end_s"] - d["start_s"] - 0.2, align="edge",
                color=SPECIES_COLOR.get(sp, plots.INK_2), label=f"{sp} ({d['scientific_name'].iloc[0]})")
    ax2.set_ylim(0, 1)
    ax2.set_ylabel("BirdNET\nconfidence", rotation=0, ha="right", va="center", fontsize=9, color=plots.INK)
    ax2.legend(loc="upper left", fontsize=8.5, ncol=len(species))
    ax2.set_xlim(0, t_end)
    ticks = np.arange(0, t_end + 1, 15)
    ax2.set_xticks(ticks)
    ax2.set_xticklabels([f"{int(x // 60)}:{int(x % 60):02d}" for x in ticks])
    ax2.set_xlabel("Time (min:s)")
    return fig


def main() -> None:
    plots.style()
    dets = pd.read_csv(ROOT / "results/birdnet_snippets.csv")
    found = json.loads((ROOT / "results/findings.json").read_text())
    summary = {}

    # Dawn: which clustered calls does each BirdNET window overlap?
    stem, title = SNIPPETS["day"]
    y, sr = features.load_snippet(ROOT / f"data/snippets/{stem}.wav")
    day = found["day"]
    calls = {"high call (cluster 2)": (plots.cluster_color(2), day["high_call_bursts_s"]),
             "low call (cluster 1)": (plots.cluster_color(1), day["low_call_bursts_s"])}
    d = dets[dets["snippet"] == stem].reset_index(drop=True)
    rows = []
    for _, r in d.iterrows():
        w = (r["start_s"], r["end_s"])
        rows.append({"window_s": list(w), "species": r["common_name"], "confidence": r["confidence"],
                     "overlaps_low_call_s": round(sum(overlap(w, b) for b in day["low_call_bursts_s"]), 2),
                     "overlaps_high_call_s": round(sum(overlap(w, b) for b in day["high_call_bursts_s"]), 2)})
    low_named = [b for b in day["low_call_bursts_s"]
                 if any(overlap(tuple(b), (r["start_s"], r["end_s"])) > 0 for _, r in d.iterrows()
                        if r["common_name"] == "Red-billed Dwarf Hornbill")]
    high_named = [b for b in day["high_call_bursts_s"]
                  if any(overlap(tuple(b), (r["start_s"], r["end_s"])) > 0.5 * (b[1] - b[0])
                         for _, r in d.iterrows())]
    summary["day"] = {"windows": rows,
                      "low_call_bursts": len(day["low_call_bursts_s"]),
                      "low_call_bursts_overlapping_a_hornbill_window": len(low_named),
                      "high_call_bursts": len(day["high_call_bursts_s"]),
                      "high_call_bursts_mostly_inside_any_birdnet_window": len(high_named)}
    fig = figure(y, sr, calls, d, title)
    fig.savefig(ROOT / "figures/birdnet_day.png", bbox_inches="tight")
    plt.close(fig)

    # Night: does BirdNET react when the caller arrives?
    stem, title = SNIPPETS["night"]
    y, sr = features.load_snippet(ROOT / f"data/snippets/{stem}.wav")
    d = dets[dets["snippet"] == stem].reset_index(drop=True)
    calls = {"1.7 kHz caller (cluster 1)": (plots.cluster_color(1), [[NIGHT_CALLER_FROM_S, len(y) / sr]])}
    before = d[d["end_s"] <= NIGHT_CALLER_FROM_S]
    after = d[d["start_s"] >= NIGHT_CALLER_FROM_S]
    summary["night"] = {"windows_with_a_detection": int(len(d)), "windows_total": int(round(len(y) / sr / 3)),
                        "species": sorted(set(d["common_name"])),
                        "confidence_before_caller": {"mean": round(before["confidence"].mean(), 2),
                                                     "max": round(before["confidence"].max(), 2)},
                        "confidence_with_caller": {"mean": round(after["confidence"].mean(), 2),
                                                   "max": round(after["confidence"].max(), 2)}}
    fig = figure(y, sr, calls, d, title)
    fig.savefig(ROOT / "figures/birdnet_night.png", bbox_inches="tight")
    plt.close(fig)

    (ROOT / "results/birdnet_vs_clusters.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
