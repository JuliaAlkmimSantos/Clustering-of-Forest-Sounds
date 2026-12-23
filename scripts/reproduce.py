"""Reproduce every figure, audio clip and number in the README from the two snippets in data/snippets.

Run from the repository root:
    python scripts/reproduce.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from soundscape import SnippetConfig, cluster_snippet, export  # noqa: E402

# The two 120 s snippets analysed in the original notebook. Offsets are seconds
# into the 24 h recording nn06c_20171105_000000.wav (start 20:07 local time).
CONFIGS = [
    SnippetConfig(name="night", path=str(ROOT / "data/snippets/night_20171105_offset60s_120s.wav"),
                  offset=0, n_components=11, n_clusters=2),
    SnippetConfig(name="day", path=str(ROOT / "data/snippets/day_20171105_offset42200s_120s.wav"),
                  offset=0, n_components=13, n_clusters=4),
]


def main() -> None:
    summaries = []
    for cfg in CONFIGS:
        result = cluster_snippet(cfg)
        summary = export(result, ROOT / "figures", ROOT / "audio", ROOT / "results")
        summaries.append(summary)
        print(f"{cfg.name}: {summary['frames']} frames, {cfg.n_clusters} clusters, "
              f"top coefficients {summary['most_discriminative_coefficients']}")
        for c in summary["clusters"]:
            print(f"   cluster {c['id']}: {c['share_of_frames']:.1%} of frames, {c['audio_seconds']} s")
    (ROOT / "results/summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
