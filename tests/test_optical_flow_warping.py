"""Tests for optical flow backends, coordinate grids, bilinear sampling, and warping."""

from __future__ import annotations

import numpy as np

from framemorph.flow import (
    backward_warp,
    bilinear_sample,
    compute_bidirectional_flow,
    compute_optical_flow,
    compute_sparse_flow_diagnostics,
    forward_splat,
    make_coordinate_grid,
)
from framemorph.flow.optical_flow import is_dis_supported


def _make_textured_pair(dx: int = 8, dy: int = 4) -> tuple[np.ndarray, np.ndarray]:
    import cv2

    h, w = 128, 128
    rng = np.random.default_rng(42)
    noise = rng.integers(20, 235, size=(h, w, 3), dtype=np.uint8)
    large = cv2.GaussianBlur(noise, (7, 7), 1.8)
    # Shift pattern right by dx, down by dy in frame B
    shifted = np.roll(np.roll(large, shift=dx, axis=1), shift=dy, axis=0)
    return large, shifted


def test_bilinear_sample_and_controlled_translation() -> None:
    img = np.arange(16, dtype=np.float32).reshape(4, 4)
    gx, gy = make_coordinate_grid(4, 4)

    # Half-pixel sampling at (0.5, 0.5) should equal average of 0, 1, 4, 5 = 2.5
    sampled, valid = bilinear_sample(img, gx + 0.5, gy + 0.5, boundary_mode="zeros")
    assert np.isclose(sampled[0, 0], 2.5, atol=1e-5)
    assert bool(valid[0, 0]) is True
    assert bool(valid[3, 3]) is False
    assert np.isclose(sampled[3, 3], 0.0)

    # Controlled integer translation: if image shifts right by +5, backward_warp needs flow_target_to_src = -5
    a, b = _make_textured_pair(dx=6, dy=0)
    flow_t2s = np.zeros((128, 128, 2), dtype=np.float32)
    flow_t2s[..., 0] = -6.0
    warped = backward_warp(a, flow_t2s, boundary_mode="border")
    interior_mae = np.mean(np.abs(warped.image[10:-10, 10:-10] - b[10:-10, 10:-10]))
    assert interior_mae < 1e-4


def test_forward_splat_creates_disocclusion_hole_mask() -> None:
    a, b = _make_textured_pair(dx=8, dy=0)
    flow_fwd = np.zeros((128, 128, 2), dtype=np.float32)
    flow_fwd[..., 0] = 8.0
    splatted = forward_splat(a, flow_fwd)
    # Leftmost 8 columns receive no splatted pixels -> validity == 0
    assert np.all(splatted.validity_mask[:, :8] == 0.0)
    assert np.mean(splatted.validity_mask[:, 8:]) > 0.99
    assert np.mean(np.abs(splatted.image[:, 8:] - b[:, 8:])) < 1e-3


def test_bidirectional_optical_flow_and_sparse_lk() -> None:
    a, b = _make_textured_pair(dx=6, dy=-2)
    bi = compute_bidirectional_flow(a, b, backend="farneback")
    assert bi.flow_forward.shape == (128, 128, 2)
    assert bi.flow_backward.shape == (128, 128, 2)
    # Mean horizontal displacement in interior should be positive (~+6 px)
    mean_dx = float(np.mean(bi.flow_forward[16:-16, 16:-16, 0]))
    assert 4.0 < mean_dx < 8.0
    assert 0.0 <= bi.metrics.reliability_score <= 1.0
    assert bi.metrics.fb_consistent_ratio is not None

    sparse = compute_sparse_flow_diagnostics(a, b)
    assert sparse.num_keypoints > 10
    assert sparse.num_tracked > 5
    assert sparse.mean_displacement_px > 3.0

    if is_dis_supported():
        dis_flow = compute_optical_flow(a, b, backend="dis")
        assert dis_flow.shape == (128, 128, 2)
        assert float(np.mean(dis_flow[16:-16, 16:-16, 0])) > 3.5
