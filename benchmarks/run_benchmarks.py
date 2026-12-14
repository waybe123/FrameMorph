"""Reproducible benchmark runner for FrameMorph."""

from __future__ import annotations

import argparse
from pathlib import Path

from framemorph.evaluation import run_full_benchmark_suite, write_benchmark_reports


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FrameMorph reproducible benchmarks.")
    parser.add_argument("--output-dir", default="benchmark_results")
    parser.add_argument("--real-video", action="append", default=None)
    args = parser.parse_args()

    real_videos = [Path(p) for p in args.real_video] if args.real_video else None
    res = run_full_benchmark_suite(
        real_videos=real_videos,
        output_dir=args.output_dir,
        resolutions=(
            ("256x256", 256, 256),
            ("480p", 854, 480),
            ("720p", 1280, 720),
            ("1080p", 1920, 1080),
        ),
    )
    artifacts = write_benchmark_reports(res, args.output_dir)
    for k, v in artifacts.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
