"""Scan the full 24 h recording for the calls found by clustering.

Needs the full recording in data/raw/ (not in git, see data/README.md).

1. Build training frames from the two analysed windows, read from the full recording, labelled with
   the clusters interpreted in the README: night chorus, night caller, dawn background, high call and
   low call (dawn clusters 0 and 1 merged, since the dendrogram shows they are one call).
2. Check on held-out data: train on alternating 10 s blocks, test on the others.
3. Train on both minutes and scan the whole day in 60 s chunks.
4. Count call events and calling time per hour -> results/detections_per_hour.csv, results/detected_events.csv,
   figures/calls_per_hour.png.
5. Write 20 random detections per call class, with a spectrogram each, to outputs/validation/ plus a
   listening sheet to fill in by ear.

Run from the repository root:  python scripts/detect_calls.py
"""
from __future__ import annotations

import csv
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from soundscape import cluster_snippet, features, plots  # noqa: E402
from soundscape.detector import CallDetector, events, raw_features, scan  # noqa: E402
from reproduce import CONFIGS  # noqa: E402
from findings import minor_as_one  # noqa: E402

RAW = ROOT / "data/raw/nn06c_20171105_000000.wav"
START = datetime(2017, 11, 5, 20, 7, 47)  # local start time given by the dataset
CLASSES = ["night chorus", "night caller", "dawn background", "high call", "low call"]
CALLS = ["night caller", "high call", "low call"]
WINDOWS = {"night": 60, "day": 42200}  # offsets (s) of the analysed 120 s windows
N_VALIDATION = 20


def training_set():
    X, y = {}, {}
    night_cfg, day_cfg = CONFIGS
    ctx = cluster_snippet(type(night_cfg)(**{**night_cfg.__dict__, "context_frames": 10}))
    night_lab = np.where(minor_as_one(ctx.labels) == 1, CLASSES.index("night caller"), CLASSES.index("night chorus"))
    day = cluster_snippet(day_cfg)
    day_map = {0: "low call", 1: "low call", 2: "high call", 3: "dawn background"}
    day_lab = np.array([CLASSES.index(day_map[int(c)]) for c in day.labels])
    for name, labels in (("night", night_lab), ("day", day_lab)):
        audio, sr = sf.read(RAW, start=WINDOWS[name] * 8000, frames=120 * 8000, dtype="float32")
        F = raw_features(audio, sr)
        n = min(len(F), len(labels))
        X[name], y[name] = F[:n], labels[:n]
    return X, y


def holdout_check(X, y, block_s: float = 10.0) -> dict:
    """Train on even 10 s blocks of both windows and test on odd blocks.

    Blocks rather than halves, because the night caller and most low calls only occur in the
    second minute. Neighbouring blocks still share background conditions, so this measures
    how well the detector reproduces the clusters, not species accuracy.
    """
    frames_per_block = int(block_s * 8000 / features.HOP_LENGTH)
    blocks = {k: (np.arange(len(X[k])) // frames_per_block) % 2 for k in X}
    Xa = np.vstack([X[k][blocks[k] == 0] for k in X])
    ya = np.concatenate([y[k][blocks[k] == 0] for k in y])
    det = CallDetector.fit(Xa, ya, CLASSES, CALLS)
    report = {}
    for k in X:
        test = blocks[k] == 1
        p = det.predict(X[k][test])
        truth = y[k][test]
        for c in np.unique(truth):
            m = truth == c
            report[CLASSES[c]] = {
                "test_frames": int(m.sum()),
                "recall": round(float(np.mean(p[m] == c)), 3),
                "rejected_as_other": round(float(np.mean(p[m] == -1)), 3),
            }
            if CLASSES[c] in CALLS and np.any(p == c):
                report[CLASSES[c]]["precision"] = round(float(np.mean(truth[p == c] == c)), 3)
    return report


def clock(t: float) -> str:
    return (START + timedelta(seconds=t)).strftime("%H:%M:%S")


def main() -> None:
    if not RAW.exists():
        sys.exit(f"Missing {RAW}. Download the full recording first (see data/README.md).")
    X, y = training_set()
    holdout = holdout_check(X, y)
    print("held-out check (train even 10 s blocks, test odd blocks):")
    for c, r in holdout.items():
        print(f"  {c:16s} {r}")

    det = CallDetector.fit(np.vstack(list(X.values())), np.concatenate(list(y.values())), CLASSES, CALLS)
    pred, sr = scan(str(RAW), det, progress=lambda i, n: print(f"  scanned {i}/{n} min", flush=True) if i % 120 == 0 else None)
    out_dir = ROOT / "outputs"
    out_dir.mkdir(exist_ok=True)
    np.savez_compressed(out_dir / "frame_predictions.npz", pred=pred.astype(np.int8), classes=np.array(CLASSES))

    hop_s = features.HOP_LENGTH / sr
    total_s = len(pred) * hop_s
    n_hours = int(np.ceil(total_s / 3600))
    all_events = {c: events(pred, CLASSES.index(c), sr) for c in CALLS}

    # per hour: events, seconds of calling, and the share of frames in each class
    rows = []
    for h in range(n_hours):
        a, b = int(h * 3600 / hop_s), int(min((h + 1) * 3600, total_s) / hop_s)
        seg = pred[a:b]
        row = {"hour": h, "local_start": clock(h * 3600)}
        for c in CALLS:
            ev = [e for e in all_events[c] if h * 3600 <= e[0] < (h + 1) * 3600]
            row[f"{c} events"] = len(ev)
            row[f"{c} seconds"] = round(sum(e[1] - e[0] for e in ev), 1)
        for i, c in enumerate(CLASSES):
            row[f"share {c}"] = round(float(np.mean(seg == i)), 4)
        row["share other"] = round(float(np.mean(seg == -1)), 4)
        rows.append(row)
    res = ROOT / "results"
    with open(res / "detections_per_hour.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(res / "detected_events.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["class", "start_s", "end_s", "local_start", "duration_s"])
        for c in CALLS:
            for s0, s1 in all_events[c]:
                w.writerow([c, round(s0, 2), round(s1, 2), clock(s0), round(s1 - s0, 2)])
    summary = {"holdout": holdout, "total_events": {c: len(all_events[c]) for c in CALLS},
               "recording_hours": round(total_s / 3600, 2), "start_local": START.isoformat()}
    (res / "detector_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # figure: one panel per call, calling seconds per hour
    plots.style()
    fig, axes = plt.subplots(len(CALLS) + 1, 1, figsize=(11, 9), sharex=True)
    hours = np.arange(n_hours)
    labels = [r["local_start"][:5] for r in rows]
    for ax, (i, c) in zip(axes, enumerate(CALLS)):
        vals = [r[f"{c} seconds"] / 60 for r in rows]
        ax.bar(hours, vals, color=plots.cluster_color(i), width=0.8)
        ax.set_ylabel("minutes\nper hour")
        ax.set_title(c.capitalize(), loc="left", fontsize=10)
    ax = axes[-1]
    ax.bar(hours, [100 * r["share other"] for r in rows], color=plots.INK_2, width=0.8)
    train_hours = sorted({int(off // 3600) for off in WINDOWS.values()})
    for a in axes:
        for th in train_hours:
            a.axvspan(th - 0.45, th + 0.45, color="#efefef", zorder=0)
    for th in train_hours:
        axes[0].text(th, axes[0].get_ylim()[1], "training\nwindow", ha="center", va="bottom", fontsize=8,
                     color=plots.INK_2)
    ax.set_ylabel("% of time")
    ax.set_title("Sound unlike any training class (\"other\")", loc="left", fontsize=10)
    ax.set_xticks(hours[::2])
    ax.set_xticklabels(labels[::2])
    ax.set_xlabel("Local time (hour starting)")
    fig.suptitle("When each call is heard over 24 hours (grey columns contain the training windows)", fontweight="bold", color=plots.INK)
    fig.tight_layout()
    fig.savefig(ROOT / "figures/calls_per_hour.png", bbox_inches="tight")
    plt.close(fig)

    # validation clips for listening
    rng = np.random.default_rng(42)
    val = out_dir / "validation"
    sheet = []
    with sf.SoundFile(RAW) as f:
        for c in CALLS:
            ev = all_events[c]
            pick = sorted(rng.choice(len(ev), min(N_VALIDATION, len(ev)), replace=False)) if ev else []
            (val / c.replace(" ", "_")).mkdir(parents=True, exist_ok=True)
            for j, idx in enumerate(pick):
                s0, s1 = ev[idx]
                a = max(0.0, s0 - 1.0)
                f.seek(int(a * sr))
                clip = f.read(int((min(s1 + 1.0, total_s) - a) * sr), dtype="float32")
                name = f"{j + 1:02d}_{clock(s0).replace(':', '')}"
                sf.write(val / c.replace(" ", "_") / f"{name}.wav", clip, sr, subtype="PCM_16")
                fig = plots.plot_spectrogram(features.spectrogram_db(clip), sr, features.HOP_LENGTH,
                                             f"{c}, detected at {clock(s0)} (1 s padding each side)")
                fig.savefig(val / c.replace(" ", "_") / f"{name}.png", bbox_inches="tight")
                plt.close(fig)
                sheet.append({"class": c, "clip": f"{c.replace(' ', '_')}/{name}.wav", "local_time": clock(s0),
                              "duration_s": round(s1 - s0, 2), "correct (y/n)": "", "notes": ""})
    with open(val / "listening_sheet.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sheet[0].keys()))
        w.writeheader()
        w.writerows(sheet)
    print(json.dumps(summary["total_events"], indent=2))
    print(f"validation clips: {len(sheet)} in {val}")


if __name__ == "__main__":
    main()
