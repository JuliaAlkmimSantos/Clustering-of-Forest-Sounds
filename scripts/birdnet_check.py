"""Ask BirdNET what the calls might be.

Runs BirdNET (Cornell Lab of Ornithology, via birdnetlib) on the two analysed snippets and on the
validation clips written by detect_calls.py. Writes results/birdnet_snippets.csv and adds BirdNET's
best suggestion to outputs/validation/listening_sheet.csv as a hint for the listening check.

The recording is sampled at 8 kHz, so it holds nothing above 4 kHz; BirdNET is less reliable on such
audio. Treat its labels as suggestions to confirm by ear, for example on xeno-canto.org.

Install the extra dependencies first:  pip install -r requirements-birdnet.txt
Run from the repository root:          python scripts/birdnet_check.py
"""
from __future__ import annotations

import csv
import logging
from datetime import datetime
from pathlib import Path

from birdnetlib import Recording
from birdnetlib.analyzer import Analyzer

ROOT = Path(__file__).resolve().parents[1]
LAT, LON = 2.2, 16.4          # northern Republic of the Congo, approximate: the exact recorder site is not published
DATE = datetime(2017, 11, 5)  # recording date, restricts suggestions to species expected there in early November
MIN_CONF = 0.1
SNIPPETS = ["data/snippets/day_20171105_offset42200s_120s.wav", "data/snippets/night_20171105_offset60s_120s.wav"]


def detect(analyzer, path: Path) -> list[dict]:
    rec = Recording(analyzer, str(path), lat=LAT, lon=LON, date=DATE, min_conf=MIN_CONF)
    rec.analyze()
    return rec.detections


def main() -> None:
    logging.disable(logging.WARNING)
    analyzer = Analyzer()

    with open(ROOT / "results/birdnet_snippets.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["snippet", "start_s", "end_s", "common_name", "scientific_name", "confidence"])
        for s in SNIPPETS:
            for d in detect(analyzer, ROOT / s):
                w.writerow([Path(s).stem, d["start_time"], d["end_time"], d["common_name"], d["scientific_name"],
                            round(d["confidence"], 3)])
                print(f"{Path(s).stem}: {d['start_time']:>5.0f}-{d['end_time']:<5.0f}s "
                      f"{d['confidence']:.2f} {d['common_name']} ({d['scientific_name']})")

    sheet_path = ROOT / "outputs/validation/listening_sheet.csv"
    if not sheet_path.exists():
        print("No validation clips yet; run scripts/detect_calls.py first.")
        return
    with open(sheet_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        dets = detect(analyzer, sheet_path.parent / row["clip"])
        best = max(dets, key=lambda d: d["confidence"]) if dets else None
        row["birdnet suggestion (hint only)"] = f"{best['common_name']} ({best['scientific_name']})" if best else ""
        row["birdnet confidence"] = round(best["confidence"], 2) if best else ""
    fields = list(rows[0].keys())
    with open(sheet_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"Added BirdNET hints to {sheet_path}")


if __name__ == "__main__":
    main()
