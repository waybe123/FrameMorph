"""Tests for PSNR/SSIM correctness, synthetic/real dataset extraction, benchmarking, and reports."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from framemorph.evaluation import (
    SYNTHETIC_CATEGORIES,
    compute_mae_mse,
    compute_psnr,
    compute_ssim,
    evaluate_interpolation,
    extract_real_video_triplets,
    generate_synthetic_triplet_suite,
    run_full_benchmark_suite,
    save_error_heatmaps,
    save_visual_comparison_grid,
    write_benchmark_reports,
)


def test_psnr_and_ssim_correctness() -> None:
    rng = np.random.default_rng(10)
    gt = rng.integers(20, 235, size=(64, 64, 3), dtype=np.uint8)
    assert np.isinf(compute_psnr(gt, gt))
    assert compute_ssim(gt, gt) == 1.0

    # Constant +10 offset across all pixels -> MSE = 100 -> PSNR = 20*log10(255/10) = 28.1308 dB
    shifted = gt + 10
    psnr = compute_psnr(shifted, gt)
    assert abs(psnr - 28.1308) < 0.02
    mae, mse = compute_mae_mse(shifted, gt)
    assert abs(mae - 10.0) < 1e-4
    assert abs(mse - 100.0) < 1e-4

    # Ground-truth absent -> quality metrics remain None (never fabricated)
    ev = evaluate_interpolation(shifted, frame_a=gt, frame_b=gt, ground_truth=None, method="test")
    assert ev.psnr_db is None
    assert ev.ssim is None
    assert ev.temporal_consistency is not None


def test_synthetic_30_triplets_and_video_extraction(sample_mp4: Path) -> None:
    syn = generate_synthetic_triplet_suite(variants_per_category=3, width=96, height=96)
    assert len(syn) == 30
    assert {s.category for s in syn} == set(SYNTHETIC_CATEGORIES)
    assert all(s.source_type == "synthetic" for s in syn)

    real_triplets = extract_real_video_triplets(sample_mp4, max_triplets=5)
    assert len(real_triplets) == 5
    assert all(s.source_type == "real" for s in real_triplets)


def test_benchmark_suite_and_report_artifacts(sample_mp4: Path, tmp_path: Path) -> None:
    result = run_full_benchmark_suite(
        real_videos=[sample_mp4],
        output_dir=tmp_path / "bench",
        resolutions=(("256x256", 256, 256),),
        methods=("duplicate", "linear", "optical_flow"),
        allow_download=False,
    )
    assert len(result.quality_summary) >= 6  # 3 methods x (synthetic + real)
    assert len(result.performance_results) >= 3
    assert len(result.video_conversion_results) == 3

    artifacts = write_benchmark_reports(result, tmp_path / "bench")
    for key in (
        "json",
        "quality_csv",
        "performance_csv",
        "quality_chart",
        "performance_chart",
        "markdown",
    ):
        assert artifacts[key].exists()
        assert artifacts[key].stat().st_size > 0

    sample = generate_synthetic_triplet_suite(variants_per_category=1, width=96, height=96)[0]
    grid = save_visual_comparison_grid(
        tmp_path / "bench" / "grid.png",
        frame_a=sample.frame_a,
        frame_b=sample.frame_b,
        ground_truth=sample.frame_mid_gt,
        predictions={"linear": sample.frame_a},
    )
    heat = save_error_heatmaps(
        tmp_path / "bench" / "heat.png",
        ground_truth=sample.frame_mid_gt,
        predictions={"linear": sample.frame_a},
    )
    assert grid.exists() and heat.exists()
