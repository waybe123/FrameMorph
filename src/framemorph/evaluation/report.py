"""Static report generation: comparison grids, error heatmaps, charts, JSON, CSV, and Markdown."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from framemorph.evaluation.benchmark import BenchmarkSuiteResult, benchmark_result_to_dict


def save_visual_comparison_grid(
    output_path: str | Path,
    *,
    frame_a: np.ndarray,
    frame_b: np.ndarray,
    ground_truth: np.ndarray,
    predictions: dict[str, np.ndarray],
    title: str = "FrameMorph Interpolation Comparison",
) -> Path:
    """Save a static PNG showing boundary frames, ground truth, predictions, and error heatmaps."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    cols = max(3, len(predictions) + 1)
    fig, axes = plt.subplots(2, cols, figsize=(3.4 * cols, 6.4), dpi=150)

    # Top row: Frame A, Frame B, Ground Truth, plus extra slots
    axes[0, 0].imshow(frame_a)
    axes[0, 0].set_title("Input Frame A (t=0)")
    axes[0, 1].imshow(ground_truth)
    axes[0, 1].set_title("Ground Truth (t=0.5)")
    axes[0, 2].imshow(frame_b)
    axes[0, 2].set_title("Input Frame B (t=1)")
    for c in range(3, cols):
        axes[0, c].axis("off")

    # Bottom row: predictions and error heatmaps
    method_items = list(predictions.items())
    for idx, (m_name, pred) in enumerate(method_items):
        if idx >= cols:
            break
        axes[1, idx].imshow(pred)
        mae = float(np.mean(np.abs(pred.astype(np.float32) - ground_truth.astype(np.float32))))
        axes[1, idx].set_title(f"{m_name}\nMAE={mae:.2f}")

    # Last column on top/bottom shows error heatmap of the final method if space allows
    if len(method_items) > 0 and cols > len(method_items):
        last_name, last_pred = method_items[-1]
        err = np.mean(
            np.abs(last_pred.astype(np.float32) - ground_truth.astype(np.float32)), axis=-1
        )
        im = axes[1, len(method_items)].imshow(err, cmap="inferno", vmin=0.0, vmax=40.0)
        axes[1, len(method_items)].set_title(f"{last_name} Abs Error")
        fig.colorbar(im, ax=axes[1, len(method_items)], fraction=0.046, pad=0.04)

    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def save_error_heatmaps(
    output_path: str | Path,
    *,
    ground_truth: np.ndarray,
    predictions: dict[str, np.ndarray],
    title: str = "Absolute Pixel Error Heatmaps (0-255 RGB)",
) -> Path:
    """Save a static PNG comparing per-method absolute error heatmaps."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = max(1, len(predictions))
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n, 3.6), dpi=150)
    if n == 1:
        axes = [axes]

    gt_f = ground_truth.astype(np.float32)
    last_im = None
    for ax, (name, pred) in zip(axes, predictions.items(), strict=True):
        err = np.mean(np.abs(pred.astype(np.float32) - gt_f), axis=-1)
        last_im = ax.imshow(err, cmap="magma", vmin=0.0, vmax=35.0)
        ax.set_title(f"{name}\nMean Err={err.mean():.2f}")
        ax.set_xticks([])
        ax.set_yticks([])

    if last_im is not None:
        fig.colorbar(last_im, ax=axes, fraction=0.025, pad=0.03)
    fig.suptitle(title, fontsize=11, fontweight="bold")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def save_quality_chart(result: BenchmarkSuiteResult, output_path: str | Path) -> Path:
    """Render static PNG bar charts comparing PSNR and SSIM across methods."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=150)

    entries = result.quality_summary
    labels = [f"{e.method}\n({e.source_type})" for e in entries]
    psnrs = [e.mean_psnr_db or 0.0 for e in entries]
    ssims = [e.mean_ssim or 0.0 for e in entries]
    x = np.arange(len(labels))

    ax1.bar(x, psnrs, color="#2563eb", alpha=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
    ax1.set_ylabel("Mean PSNR (dB)")
    ax1.set_title("Interpolation Quality: PSNR (Higher is Better)")
    ax1.grid(axis="y", alpha=0.3)

    ax2.bar(x, ssims, color="#059669", alpha=0.9)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
    ax2.set_ylabel("Mean SSIM")
    ax2.set_ylim(0.0, 1.05)
    ax2.set_title("Interpolation Quality: SSIM (Higher is Better)")
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def save_performance_chart(result: BenchmarkSuiteResult, output_path: str | Path) -> Path:
    """Render static PNG charts comparing interpolation FPS across resolutions and devices."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.4), dpi=150)

    entries = result.performance_results
    labels = [f"{e.method} ({e.device})\n{e.resolution}" for e in entries]
    fps_vals = [e.generated_fps for e in entries]
    lat_vals = [e.steady_state_latency_ms for e in entries]
    x = np.arange(len(labels))

    ax1.barh(x, fps_vals, color="#7c3aed", alpha=0.9)
    ax1.set_yticks(x)
    ax1.set_yticklabels(labels, fontsize=7.5)
    ax1.set_xlabel("Generated Pair FPS")
    ax1.set_title("Steady-State Throughput (Pair FPS)")
    ax1.grid(axis="x", alpha=0.3)

    ax2.barh(x, lat_vals, color="#ea580c", alpha=0.9)
    ax2.set_yticks(x)
    ax2.set_yticklabels(labels, fontsize=7.5)
    ax2.set_xlabel("Latency per Pair (ms)")
    ax2.set_title("Steady-State Latency (Lower is Better)")
    ax2.grid(axis="x", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def write_benchmark_reports(
    result: BenchmarkSuiteResult,
    output_dir: str | Path,
) -> dict[str, Path]:
    """Write JSON, CSV, Markdown, and PNG chart reports for a benchmark suite run."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    artifacts: dict[str, Path] = {}

    json_path = out / "benchmark_report.json"
    json_path.write_text(json.dumps(benchmark_result_to_dict(result), indent=2), encoding="utf-8")
    artifacts["json"] = json_path

    qual_csv = out / "quality_results.csv"
    if result.quality_summary:
        with qual_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(asdict(result.quality_summary[0]).keys()))
            writer.writeheader()
            for q in result.quality_summary:
                writer.writerow(asdict(q))
        artifacts["quality_csv"] = qual_csv

    perf_csv = out / "performance_results.csv"
    if result.performance_results:
        with perf_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f, fieldnames=list(asdict(result.performance_results[0]).keys())
            )
            writer.writeheader()
            for p in result.performance_results:
                writer.writerow(asdict(p))
        artifacts["performance_csv"] = perf_csv

    if result.quality_summary:
        artifacts["quality_chart"] = save_quality_chart(result, out / "quality_comparison.png")
    if result.performance_results:
        artifacts["performance_chart"] = save_performance_chart(
            result, out / "performance_comparison.png"
        )

    md_path = out / "benchmark_summary.md"
    hw = result.hardware
    lines = [
        "# FrameMorph Benchmark Summary",
        "",
        "## Hardware Environment",
        "",
        f"- OS: `{hw.os_name}`",
        f"- CPU: {hw.cpu_count_physical} physical / {hw.cpu_count_logical} logical cores",
        f"- RAM: {hw.ram_total_mb:.1f} MB total ({hw.ram_available_mb:.1f} MB available)",
        f"- GPU: `{hw.gpu_name or 'None'}` (VRAM: {hw.vram_total_mb:.1f} MB)",
        f"- CUDA Available: `{hw.cuda_available}`",
        "",
        "## Quality Benchmarks (RGB, 0-255 uint8, border_crop=0 px)",
        "",
        "| Method | Source | Samples | PSNR (dB) | SSIM | MAE | Warping Error | Temporal Consistency |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for q in result.quality_summary:
        lines.append(
            f"| {q.method} | {q.source_type} | {q.num_samples} | "
            f"{q.mean_psnr_db} | {q.mean_ssim} | {q.mean_mae} | "
            f"{q.mean_warping_error} | {q.mean_temporal_consistency} |"
        )

    lines.extend(
        [
            "",
            "## Performance Benchmarks (Load Time Separated from Steady-State Inference)",
            "",
            "| Method | Device | Resolution | Load Time (s) | Latency (ms) | Pair FPS | Peak RAM (MB) | Peak VRAM (MB) |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for p in result.performance_results:
        lines.append(
            f"| {p.method} | {p.device} | {p.resolution} ({p.width}x{p.height}) | "
            f"{p.model_load_time_sec} | {p.steady_state_latency_ms} | {p.generated_fps} | "
            f"{p.peak_ram_mb} | {p.peak_vram_mb} |"
        )

    if result.video_conversion_results:
        lines.extend(
            [
                "",
                "## End-to-End Video Conversion Benchmarks (Target 60 FPS)",
                "",
                "| Method | Device | Video | Resolution | Input FPS | Output Frames | Duration (s) | E2E FPS | Peak RAM (MB) | Peak VRAM (MB) |",
                "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for v in result.video_conversion_results:
            lines.append(
                f"| {v.method} | {v.device} | {v.input_video} | {v.resolution} | "
                f"{v.input_fps:.2f} | {v.output_frames} | {v.conversion_duration_sec} | "
                f"{v.end_to_end_fps} | {v.peak_ram_mb} | {v.peak_vram_mb} |"
            )

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    artifacts["markdown"] = md_path
    return artifacts
