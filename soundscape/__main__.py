"""Command line entry point.

Example:
    python -m soundscape data/snippets/night_20171105_offset60s_120s.wav --name night \
        --n-clusters 2 --n-components 11 --out outputs
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .pipeline import SnippetConfig, cluster_snippet, export


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="soundscape", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("audio", help="WAV file (the whole recording or an already cut snippet)")
    p.add_argument("--name", required=True, help="label used in output file names, e.g. night")
    p.add_argument("--offset", type=float, default=0.0, help="start time in seconds")
    p.add_argument("--duration", type=float, default=None, help="length in seconds (default: to the end)")
    p.add_argument("--n-clusters", type=int, default=2)
    p.add_argument("--n-components", type=int, default=11, help="PCA components kept before clustering")
    p.add_argument("--out", default="outputs", help="folder that receives figures/, audio/ and results/")
    a = p.parse_args(argv)

    cfg = SnippetConfig(
        name=a.name, path=a.audio, offset=a.offset, duration=a.duration,
        n_components=a.n_components, n_clusters=a.n_clusters,
    )
    result = cluster_snippet(cfg)
    out = Path(a.out)
    summary = export(result, out / "figures", out / "audio", out / "results")
    print(json.dumps({k: v for k, v in summary.items() if k != "clusters"}, indent=2))
    for c in summary["clusters"]:
        print(f"cluster {c['id']}: {c['share_of_frames']:.0%} of frames, {c['audio_seconds']} s of audio")


if __name__ == "__main__":
    main()
