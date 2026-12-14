"""Evaluation metrics, benchmark datasets, runners, and static report generation."""

from framemorph.evaluation.benchmark import (
    BenchmarkSuiteResult,
    PerformanceBenchmarkEntry,
    QualityBenchmarkEntry,
    VideoConversionBenchmarkEntry,
    benchmark_result_to_dict,
    run_full_benchmark_suite,
    run_performance_benchmark,
    run_quality_benchmark,
)
from framemorph.evaluation.dataset import (
    SYNTHETIC_CATEGORIES,
    TripletSample,
    extract_real_video_triplets,
    generate_synthetic_triplet_suite,
)
from framemorph.evaluation.metrics import (
    EvaluationResult,
    compute_flow_error,
    compute_mae_mse,
    compute_psnr,
    compute_ssim,
    compute_temporal_consistency,
    compute_warping_error,
    evaluate_interpolation,
)
from framemorph.evaluation.report import (
    save_error_heatmaps,
    save_performance_chart,
    save_quality_chart,
    save_visual_comparison_grid,
    write_benchmark_reports,
)

__all__ = [
    "BenchmarkSuiteResult",
    "EvaluationResult",
    "PerformanceBenchmarkEntry",
    "QualityBenchmarkEntry",
    "SYNTHETIC_CATEGORIES",
    "TripletSample",
    "VideoConversionBenchmarkEntry",
    "benchmark_result_to_dict",
    "compute_flow_error",
    "compute_mae_mse",
    "compute_psnr",
    "compute_ssim",
    "compute_temporal_consistency",
    "compute_warping_error",
    "evaluate_interpolation",
    "extract_real_video_triplets",
    "generate_synthetic_triplet_suite",
    "run_full_benchmark_suite",
    "run_performance_benchmark",
    "run_quality_benchmark",
    "save_error_heatmaps",
    "save_performance_chart",
    "save_quality_chart",
    "save_visual_comparison_grid",
    "write_benchmark_reports",
]
