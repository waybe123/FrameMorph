"""Reproducible quality and multi-resolution performance benchmarking for FrameMorph."""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from framemorph.config import InterpolationConfig
from framemorph.evaluation.dataset import (
    TripletSample,
    extract_real_video_triplets,
    generate_synthetic_triplet_suite,
)
from framemorph.evaluation.metrics import EvaluationResult, evaluate_interpolation
from framemorph.hardware import HardwareProfile, MemoryTracker, detect_hardware, release_memory
from framemorph.interpolators.factory import create_interpolator
from framemorph.pipeline.converter import VideoConverter

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class QualityBenchmarkEntry:
    """Aggregated quality results for one method on one dataset source type."""

    method: str
    source_type: str  # "synthetic" or "real"
    num_samples: int
    mean_psnr_db: float | None
    mean_ssim: float | None
    mean_mae: float | None
    mean_mse: float | None
    mean_warping_error: float | None
    mean_temporal_consistency: float | None
    border_crop_px: int = 0


@dataclass(frozen=True, slots=True)
class PerformanceBenchmarkEntry:
    """Measured latency, throughput, and memory footprint for a resolution/device pair."""

    method: str
    device: str
    resolution: str
    width: int
    height: int
    model_load_time_sec: float
    steady_state_latency_ms: float
    generated_fps: float
    peak_ram_mb: float
    peak_vram_mb: float


@dataclass(frozen=True, slots=True)
class VideoConversionBenchmarkEntry:
    """End-to-end streaming video conversion benchmark entry."""

    method: str
    device: str
    input_video: str
    resolution: str
    input_fps: float
    target_fps: float
    output_frames: int
    conversion_duration_sec: float
    end_to_end_fps: float
    peak_ram_mb: float
    peak_vram_mb: float


@dataclass(frozen=True, slots=True)
class BenchmarkSuiteResult:
    """Full reproducible benchmark output bundle."""

    hardware: HardwareProfile
    quality_summary: tuple[QualityBenchmarkEntry, ...]
    per_sample_quality: tuple[dict[str, Any], ...]
    performance_results: tuple[PerformanceBenchmarkEntry, ...]
    video_conversion_results: tuple[VideoConversionBenchmarkEntry, ...]


def _finite_mean(values: list[float | None]) -> float | None:
    clean = [v for v in values if v is not None and np.isfinite(v)]
    if not clean:
        return None
    return round(float(np.mean(clean)), 4)


def run_quality_benchmark(
    samples: list[TripletSample],
    methods: tuple[str, ...] = ("duplicate", "linear", "optical_flow", "neural"),
    *,
    device: str = "auto",
    neural_model: str = "rife_v4.25_lite",
    allow_download: bool = True,
    border_crop: int = 0,
) -> tuple[list[QualityBenchmarkEntry], list[dict[str, Any]]]:
    """Evaluate interpolation methods on synthetic and/or real triplets."""
    summaries: list[QualityBenchmarkEntry] = []
    per_sample_rows: list[dict[str, Any]] = []

    for method in methods:
        cfg = InterpolationConfig(
            method=method,  # type: ignore[arg-type]
            device=device,  # type: ignore[arg-type]
            neural_model=neural_model,
            extra={"allow_download": allow_download},
        )
        try:
            interp = create_interpolator(cfg)
        except Exception as exc:
            logger.warning("Skipping method '%s' in quality benchmark: %s", method, exc)
            continue

        by_source: dict[str, list[EvaluationResult]] = {}
        try:
            for sample in samples:
                pred = interp.interpolate(sample.frame_a, sample.frame_b, time=sample.time)
                ev = evaluate_interpolation(
                    pred,
                    frame_a=sample.frame_a,
                    frame_b=sample.frame_b,
                    ground_truth=sample.frame_mid_gt,
                    method=method,
                    border_crop=border_crop,
                )
                by_source.setdefault(sample.source_type, []).append(ev)
                per_sample_rows.append(
                    {
                        "sample_id": sample.sample_id,
                        "category": sample.category,
                        "source_type": sample.source_type,
                        "method": method,
                        "psnr_db": ev.psnr_db,
                        "ssim": ev.ssim,
                        "mae": ev.mae,
                        "mse": ev.mse,
                        "warping_error": ev.warping_error,
                        "temporal_consistency": ev.temporal_consistency,
                    }
                )
        except Exception as exc:
            logger.warning("Method '%s' failed during quality benchmark: %s", method, exc)
        finally:
            interp.unload()
            release_memory(clear_cuda=True)

        for src_type, evs in by_source.items():
            summaries.append(
                QualityBenchmarkEntry(
                    method=method,
                    source_type=src_type,
                    num_samples=len(evs),
                    mean_psnr_db=_finite_mean([e.psnr_db for e in evs]),
                    mean_ssim=_finite_mean([e.ssim for e in evs]),
                    mean_mae=_finite_mean([e.mae for e in evs]),
                    mean_mse=_finite_mean([e.mse for e in evs]),
                    mean_warping_error=_finite_mean([e.warping_error for e in evs]),
                    mean_temporal_consistency=_finite_mean([e.temporal_consistency for e in evs]),
                    border_crop_px=border_crop,
                )
            )

    return summaries, per_sample_rows


def run_performance_benchmark(
    resolutions: tuple[tuple[str, int, int], ...] = (
        ("256x256", 256, 256),
        ("480p", 854, 480),
        ("720p", 1280, 720),
    ),
    methods: tuple[str, ...] = ("duplicate", "linear", "optical_flow", "neural"),
    devices: tuple[str, ...] = ("cpu", "cuda"),
    *,
    warmup_iters: int = 2,
    measure_iters: int = 5,
    neural_model: str = "rife_v4.25_lite",
    allow_download: bool = True,
) -> list[PerformanceBenchmarkEntry]:
    """Measure separated load time, steady-state latency, FPS, peak RAM, and peak VRAM."""
    hw = detect_hardware()
    entries: list[PerformanceBenchmarkEntry] = []

    for res_label, w, h in resolutions:
        rng = np.random.default_rng(123)
        base = rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8)
        frame_a = cv2.GaussianBlur(base, (5, 5), 1.2)
        frame_b = np.roll(frame_a, shift=8, axis=1)

        for method in methods:
            # Classical baselines only run on CPU; skip duplicate CUDA rows
            method_devices = (
                ("cpu",) if method in {"duplicate", "linear", "optical_flow"} else devices
            )
            for dev in method_devices:
                if dev == "cuda" and not hw.cuda_available:
                    continue

                cfg = InterpolationConfig(
                    method=method,  # type: ignore[arg-type]
                    device=dev,  # type: ignore[arg-type]
                    neural_model=neural_model,
                    extra={"allow_download": allow_download},
                )
                try:
                    interp = create_interpolator(cfg)
                    load_time = 0.0
                    if hasattr(interp, "load"):
                        interp.load()
                        load_time = float(getattr(interp, "model_load_time_sec", 0.0))

                    # Warmup runs
                    for _ in range(warmup_iters):
                        _ = interp.interpolate(frame_a, frame_b, time=0.5)

                    tracker = MemoryTracker(track_cuda=(dev == "cuda"))
                    latencies_ms: list[float] = []
                    with tracker:
                        for _ in range(measure_iters):
                            t0 = time.perf_counter()
                            _ = interp.interpolate(frame_a, frame_b, time=0.5)
                            if dev == "cuda":
                                try:
                                    import torch

                                    torch.cuda.synchronize()
                                except Exception:
                                    pass
                            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                            tracker.sample()

                    mean_ms = float(np.mean(latencies_ms))
                    entries.append(
                        PerformanceBenchmarkEntry(
                            method=method,
                            device=dev,
                            resolution=res_label,
                            width=w,
                            height=h,
                            model_load_time_sec=round(load_time, 4),
                            steady_state_latency_ms=round(mean_ms, 3),
                            generated_fps=round(1000.0 / max(mean_ms, 1e-4), 3),
                            peak_ram_mb=round(tracker.peak_ram_mb, 2),
                            peak_vram_mb=round(tracker.peak_vram_mb, 2),
                        )
                    )
                except Exception as exc:
                    logger.warning(
                        "Skipping perf entry (%s, %s, %s): %s", method, dev, res_label, exc
                    )
                finally:
                    if "interp" in locals():
                        interp.unload()
                    release_memory(clear_cuda=True)

    return entries


def run_full_benchmark_suite(
    *,
    real_videos: list[str | Path] | None = None,
    output_dir: str | Path | None = None,
    resolutions: tuple[tuple[str, int, int], ...] = (
        ("256x256", 256, 256),
        ("480p", 854, 480),
        ("720p", 1280, 720),
        ("1080p", 1920, 1080),
    ),
    methods: tuple[str, ...] = ("duplicate", "linear", "optical_flow", "neural"),
    allow_download: bool = True,
) -> BenchmarkSuiteResult:
    """Run synthetic + real quality benchmarks, multi-resolution perf, and video conversion benchmarks."""
    hw = detect_hardware()
    samples: list[TripletSample] = generate_synthetic_triplet_suite(variants_per_category=3)
    if real_videos:
        for vp in real_videos:
            samples.extend(extract_real_video_triplets(vp, max_triplets=10, category=Path(vp).stem))

    quality_summary, per_sample = run_quality_benchmark(
        samples,
        methods=methods,
        device="auto",
        allow_download=allow_download,
    )
    perf_results = run_performance_benchmark(
        resolutions=resolutions,
        methods=methods,
        devices=("cpu", "cuda") if hw.cuda_available else ("cpu",),
        allow_download=allow_download,
    )

    conv_entries: list[VideoConversionBenchmarkEntry] = []
    if real_videos and output_dir is not None:
        out_root = Path(output_dir) / "converted_videos"
        out_root.mkdir(parents=True, exist_ok=True)
        test_vid = Path(real_videos[0])
        for method in methods:
            dev = "cuda" if (method == "neural" and hw.cuda_available) else "cpu"
            cfg = InterpolationConfig(
                method=method,  # type: ignore[arg-type]
                device=dev,  # type: ignore[arg-type]
                unload_after_run=True,
                extra={"allow_download": allow_download},
            )
            try:
                conv = VideoConverter(config=cfg)
                out_file = out_root / f"{test_vid.stem}_{method}_60fps.mp4"
                res = conv.convert(test_vid, out_file, target_fps=60.0, audio_policy="remove")
                s = res.stats
                conv_entries.append(
                    VideoConversionBenchmarkEntry(
                        method=method,
                        device=dev,
                        input_video=test_vid.name,
                        resolution=f"{s.validation.width}x{s.validation.height}"
                        if s.validation
                        else "unknown",
                        input_fps=s.input_fps,
                        target_fps=60.0,
                        output_frames=s.output_frames,
                        conversion_duration_sec=s.elapsed_sec,
                        end_to_end_fps=s.end_to_end_fps,
                        peak_ram_mb=s.peak_ram_mb,
                        peak_vram_mb=s.peak_vram_mb,
                    )
                )
            except Exception as exc:
                logger.warning("Video conversion benchmark failed for %s: %s", method, exc)

    return BenchmarkSuiteResult(
        hardware=hw,
        quality_summary=tuple(quality_summary),
        per_sample_quality=tuple(per_sample),
        performance_results=tuple(perf_results),
        video_conversion_results=tuple(conv_entries),
    )


def benchmark_result_to_dict(result: BenchmarkSuiteResult) -> dict[str, Any]:
    """Serialize a :class:`BenchmarkSuiteResult` into JSON-friendly dictionaries."""
    return {
        "hardware": asdict(result.hardware),
        "quality_summary": [asdict(q) for q in result.quality_summary],
        "per_sample_quality": list(result.per_sample_quality),
        "performance_results": [asdict(p) for p in result.performance_results],
        "video_conversion_results": [asdict(v) for v in result.video_conversion_results],
    }
