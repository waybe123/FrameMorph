"""Command-line interface for FrameMorph."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict
from pathlib import Path

from PIL import Image

from framemorph import __version__
from framemorph.config import InterpolationConfig
from framemorph.evaluation.benchmark import run_full_benchmark_suite
from framemorph.evaluation.metrics import evaluate_interpolation
from framemorph.evaluation.report import write_benchmark_reports
from framemorph.interpolators.factory import FrameInterpolator
from framemorph.pipeline.converter import VideoConverter
from framemorph.pipeline.slowmo import SlowMotionGenerator
from framemorph.video.metadata import SUPPORTED_VIDEO_EXTENSIONS, inspect_video


def _load_rgb_image(path: str | Path):
    import numpy as np

    with Image.open(path) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def _save_rgb_image(arr, path: str | Path) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(out)


def _cmd_inspect(args: argparse.Namespace) -> int:
    meta = inspect_video(args.video)
    payload = asdict(meta)
    if not args.timestamps:
        payload["frame_timestamps_count"] = len(meta.frame_timestamps)
        payload["frame_timestamps"] = list(meta.frame_timestamps[:10])
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_interpolate(args: argparse.Namespace) -> int:
    frame_a = _load_rgb_image(args.frame_a)
    frame_b = _load_rgb_image(args.frame_b)
    cfg = InterpolationConfig(
        method=args.method,
        device=args.device,
        flow_backend=args.flow_backend,
        neural_model=args.neural_model,
    )
    interp = FrameInterpolator(config=cfg)
    try:
        out = interp.interpolate(frame_a, frame_b, time=args.time)
        _save_rgb_image(out, args.output)
        print(
            json.dumps(
                {
                    "output": str(args.output),
                    "shape": list(out.shape),
                    "time": args.time,
                    "method": args.method,
                },
                indent=2,
            )
        )
    finally:
        interp.unload()
    return 0


def _cmd_convert(args: argparse.Namespace) -> int:
    cfg = InterpolationConfig(
        method=args.method,
        device=args.device,
        flow_backend=args.flow_backend,
        neural_model=args.neural_model,
        scene_detection=not args.no_scene_detect,
        scene_threshold=args.scene_threshold,
        validate_output=not args.no_validate,
        unload_after_run=True,
    )
    converter = VideoConverter(config=cfg)
    result = converter.convert(
        args.input,
        args.output,
        target_fps=args.fps,
        audio_policy=args.audio,
    )
    print(json.dumps(asdict(result.stats), indent=2))
    return 0


def _cmd_slowmo(args: argparse.Namespace) -> int:
    cfg = InterpolationConfig(
        method=args.method,
        device=args.device,
        flow_backend=args.flow_backend,
        neural_model=args.neural_model,
        scene_detection=not args.no_scene_detect,
        scene_threshold=args.scene_threshold,
        validate_output=not args.no_validate,
        unload_after_run=True,
    )
    generator = SlowMotionGenerator(config=cfg)
    result = generator.generate(
        args.input,
        args.output,
        slowdown_factor=args.factor,
        target_fps=args.fps,
        audio_policy=args.audio,
    )
    print(json.dumps(asdict(result.stats), indent=2))
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    pred = _load_rgb_image(args.pred)
    frame_a = _load_rgb_image(args.frame_a) if args.frame_a else None
    frame_b = _load_rgb_image(args.frame_b) if args.frame_b else None
    gt = _load_rgb_image(args.gt) if args.gt else None
    res = evaluate_interpolation(
        pred,
        frame_a=frame_a,
        frame_b=frame_b,
        ground_truth=gt,
        method=args.method,
        border_crop=args.border_crop,
        include_lpips=args.lpips,
    )
    print(json.dumps(asdict(res), indent=2))
    return 0


def _cmd_batch(args: argparse.Namespace) -> int:
    in_dir = Path(args.input_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    videos = sorted(
        p
        for p in in_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS
    )
    if not videos:
        print(f"No supported video files found in '{in_dir}'.", file=sys.stderr)
        return 1

    cfg = InterpolationConfig(
        method=args.method,
        device=args.device,
        flow_backend=args.flow_backend,
        neural_model=args.neural_model,
        unload_after_run=True,
    )
    converter = VideoConverter(config=cfg)
    summaries = []
    for vid in videos:
        target = out_dir / f"{vid.stem}_{int(round(args.fps))}fps{vid.suffix}"
        res = converter.convert(vid, target, target_fps=args.fps, audio_policy=args.audio)
        summaries.append(asdict(res.stats))
    print(json.dumps(summaries, indent=2))
    return 0


def _parse_resolutions(spec: str) -> tuple[tuple[str, int, int], ...]:
    presets = {
        "256x256": ("256x256", 256, 256),
        "480p": ("480p", 854, 480),
        "720p": ("720p", 1280, 720),
        "1080p": ("1080p", 1920, 1080),
    }
    out = []
    for token in spec.split(","):
        t = token.strip().lower()
        if t in presets:
            out.append(presets[t])
        elif "x" in t:
            w_s, h_s = t.split("x", 1)
            out.append((t, int(w_s), int(h_s)))
    return tuple(out) or (presets["256x256"], presets["480p"], presets["720p"])


def _cmd_benchmark(args: argparse.Namespace) -> int:
    methods = tuple(m.strip() for m in args.methods.split(",") if m.strip())
    resolutions = _parse_resolutions(args.resolutions)
    real_videos = [Path(p) for p in args.real_video] if args.real_video else None

    result = run_full_benchmark_suite(
        real_videos=real_videos,
        output_dir=args.output_dir,
        resolutions=resolutions,
        methods=methods,
        allow_download=not args.no_download,
    )
    artifacts = write_benchmark_reports(result, args.output_dir)
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "artifacts": {k: str(v) for k, v in artifacts.items()},
                "quality_entries": len(result.quality_summary),
                "performance_entries": len(result.performance_results),
                "video_conversion_entries": len(result.video_conversion_results),
            },
            indent=2,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Create the top-level ``framemorph`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="framemorph",
        description="FrameMorph: Video frame interpolation, optical flow, and temporal quality toolkit.",
    )
    parser.add_argument("--version", action="version", version=f"framemorph {__version__}")
    parser.add_argument("--verbose", action="store_true", help="Enable info logging.")

    sub = parser.add_subparsers(dest="command", required=True)

    p_insp = sub.add_parser("inspect", help="Extract video metadata, audio info, and timestamps.")
    p_insp.add_argument("video", help="Path to input video file.")
    p_insp.add_argument("--timestamps", action="store_true", help="Print all frame timestamps.")
    p_insp.set_defaults(func=_cmd_inspect)

    def add_interp_args(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--method",
            default="optical_flow",
            choices=["duplicate", "linear", "optical_flow", "neural"],
        )
        p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
        p.add_argument("--flow-backend", default="farneback", choices=["farneback", "dis", "raft"])
        p.add_argument("--neural-model", default="rife_v4.25_lite")

    p_pair = sub.add_parser(
        "interpolate", help="Interpolate a single intermediate image between two frames."
    )
    p_pair.add_argument("frame_a")
    p_pair.add_argument("frame_b")
    p_pair.add_argument("output")
    p_pair.add_argument("--time", type=float, default=0.5)
    add_interp_args(p_pair)
    p_pair.set_defaults(func=_cmd_interpolate)

    p_conv = sub.add_parser("convert", help="Convert video to target FPS preserving duration.")
    p_conv.add_argument("input")
    p_conv.add_argument("output")
    p_conv.add_argument("--fps", type=float, required=True)
    p_conv.add_argument("--audio", default="preserve", choices=["preserve", "remove"])
    p_conv.add_argument("--scene-threshold", type=float, default=0.35)
    p_conv.add_argument("--no-scene-detect", action="store_true")
    p_conv.add_argument("--no-validate", action="store_true")
    add_interp_args(p_conv)
    p_conv.set_defaults(func=_cmd_convert)

    p_slow = sub.add_parser(
        "slowmo", help="Generate slow-motion video by scaling playback duration."
    )
    p_slow.add_argument("input")
    p_slow.add_argument("output")
    p_slow.add_argument("--factor", type=float, default=2.0)
    p_slow.add_argument("--fps", type=float, default=None)
    p_slow.add_argument("--audio", default="remove", choices=["remove", "stretch", "preserve"])
    p_slow.add_argument("--scene-threshold", type=float, default=0.35)
    p_slow.add_argument("--no-scene-detect", action="store_true")
    p_slow.add_argument("--no-validate", action="store_true")
    add_interp_args(p_slow)
    p_slow.set_defaults(func=_cmd_slowmo)

    p_eval = sub.add_parser(
        "evaluate", help="Evaluate an interpolated frame against optional ground truth."
    )
    p_eval.add_argument("pred", help="Predicted intermediate image.")
    p_eval.add_argument("--frame-a", default=None)
    p_eval.add_argument("--frame-b", default=None)
    p_eval.add_argument("--gt", default=None)
    p_eval.add_argument("--method", default="unknown")
    p_eval.add_argument("--border-crop", type=int, default=0)
    p_eval.add_argument("--lpips", action="store_true")
    p_eval.set_defaults(func=_cmd_evaluate)

    p_batch = sub.add_parser("batch", help="Batch convert all videos in a directory.")
    p_batch.add_argument("input_dir")
    p_batch.add_argument("output_dir")
    p_batch.add_argument("--fps", type=float, required=True)
    p_batch.add_argument("--audio", default="preserve", choices=["preserve", "remove"])
    add_interp_args(p_batch)
    p_batch.set_defaults(func=_cmd_batch)

    p_bench = sub.add_parser(
        "benchmark", help="Run reproducible quality and performance benchmarks."
    )
    p_bench.add_argument("--output-dir", default="benchmark_results")
    p_bench.add_argument("--methods", default="duplicate,linear,optical_flow,neural")
    p_bench.add_argument("--resolutions", default="256x256,480p,720p")
    p_bench.add_argument("--real-video", action="append", default=None)
    p_bench.add_argument("--no-download", action="store_true")
    p_bench.set_defaults(func=_cmd_benchmark)

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
