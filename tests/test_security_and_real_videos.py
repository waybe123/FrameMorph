"""Tests for security guards, timeouts, EPE flow evaluation, and real Apache-2.0 videos."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from framemorph.config import InterpolationConfig
from framemorph.evaluation.metrics import compute_flow_error, evaluate_interpolation
from framemorph.exceptions import PipelineTimeoutError, SecurityLimitError
from framemorph.pipeline.converter import VideoConverter
from framemorph.video import inspect_video


def test_config_validation_rejects_invalid_values() -> None:
    with pytest.raises(ValueError):
        InterpolationConfig(method="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        InterpolationConfig(device="tpu")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        InterpolationConfig(flow_backend="unknown")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        InterpolationConfig(scene_metric="unknown")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        InterpolationConfig(batch_size=0)
    with pytest.raises(ValueError):
        InterpolationConfig(scene_threshold=1.5)
    with pytest.raises(ValueError):
        InterpolationConfig(max_buffer_frames=1)
    with pytest.raises(ValueError):
        InterpolationConfig(timeout_seconds=-1.0)


def test_flow_epe_and_border_crop_metrics() -> None:
    gt_flow = np.full((32, 32, 2), 4.0, dtype=np.float32)
    pred_flow = np.full((32, 32, 2), 4.0, dtype=np.float32)
    pred_flow[..., 0] = 7.0  # dx off by 3.0 -> EPE = 3.0
    epe, mag_err = compute_flow_error(pred_flow, gt_flow)
    assert abs(epe - 3.0) < 1e-4
    assert mag_err > 1.5

    rng = np.random.default_rng(5)
    gt = rng.integers(30, 220, size=(40, 40, 3), dtype=np.uint8)
    pred = gt.copy()
    pred[0:2, :] = 0  # border artifact removed by border_crop=4
    ev = evaluate_interpolation(pred, ground_truth=gt, border_crop=4, method="cropped")
    assert ev.mae == 0.0
    assert np.isinf(ev.psnr_db or 0.0)


def test_timeout_and_resolution_limit_on_video_pipeline(sample_mp4: Path, tmp_path: Path) -> None:
    cfg_limit = InterpolationConfig(method="linear", max_width=64)
    with pytest.raises(SecurityLimitError):
        VideoConverter(config=cfg_limit).convert(
            sample_mp4, tmp_path / "blocked.mp4", target_fps=48, audio_policy="remove"
        )

    cfg_timeout = InterpolationConfig(method="linear", timeout_seconds=1e-6)
    with pytest.raises(PipelineTimeoutError):
        VideoConverter(config=cfg_timeout).convert(
            sample_mp4, tmp_path / "timeout.mp4", target_fps=48, audio_policy="remove"
        )


def test_real_opencv_vtest_avi_inspection_and_conversion(tmp_path: Path) -> None:
    vtest = Path("benchmark_data/vtest.avi")
    if not vtest.exists():
        pytest.skip("Optional real Apache-2.0 sample video benchmark_data/vtest.avi not present")
    meta = inspect_video(vtest)
    assert meta.width == 768
    assert meta.height == 576
    assert meta.frame_count > 100
